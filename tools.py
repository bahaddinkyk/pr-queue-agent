"""GitHub tools the agent can call. Every function returns a small, JSON-safe dict
so the model sees compact evidence and the traces stay readable."""

from __future__ import annotations

import os
from datetime import datetime, timezone

import requests

API = "https://api.github.com"
TIMEOUT = 20


class ToolError(Exception):
    """A tool failed in a way the model should be told about."""


def _get(path: str, params: dict | None = None):
    headers = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"}
    token = os.environ.get("GITHUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    resp = requests.get(f"{API}{path}", headers=headers, params=params, timeout=TIMEOUT)
    if resp.status_code == 404:
        raise ToolError(f"GitHub returned 404 for {path}")
    if resp.status_code == 403:
        if resp.headers.get("X-RateLimit-Remaining") == "0":
            raise ToolError("GitHub rate limit reached")
        raise ToolError(f"GitHub refused access to {path} (403): {resp.text[:120]}")
    resp.raise_for_status()
    return resp.json()


def _days_since(iso: str) -> int:
    then = datetime.fromisoformat(iso.replace("Z", "+00:00"))
    return max(0, (datetime.now(timezone.utc) - then).days)


def list_open_pull_requests(repo: str, limit: int = 10) -> dict:
    """List the open pull requests that have waited longest without an update."""
    limit = max(1, min(int(limit), 20))
    prs = _get(
        f"/repos/{repo}/pulls",
        {"state": "open", "sort": "updated", "direction": "asc", "per_page": limit},
    )
    return {
        "repo": repo,
        "count": len(prs),
        "pull_requests": [
            {
                "number": p["number"],
                "title": p["title"][:90],
                "author": p["user"]["login"],
                "draft": p["draft"],
                "days_since_update": _days_since(p["updated_at"]),
                "age_days": _days_since(p["created_at"]),
                "labels": [l["name"] for l in p["labels"]][:5],
            }
            for p in prs
        ],
    }


def get_pull_request_details(repo: str, number: int) -> dict:
    """Get size, review state and CI state for one pull request."""
    number = int(number)
    pr = _get(f"/repos/{repo}/pulls/{number}")
    reviews = _get(f"/repos/{repo}/pulls/{number}/reviews", {"per_page": 50})
    latest: dict[str, str] = {}
    for r in reviews:
        if r.get("user") and r["state"] in {"APPROVED", "CHANGES_REQUESTED", "COMMENTED"}:
            latest[r["user"]["login"]] = r["state"]
    sha = pr["head"]["sha"]
    legacy = _get(f"/repos/{repo}/commits/{sha}/status")
    runs = _get(f"/repos/{repo}/commits/{sha}/check-runs", {"per_page": 50}).get("check_runs", [])
    failed = [s["context"] for s in legacy.get("statuses", []) if s["state"] in {"failure", "error"}]
    failed += [r["name"] for r in runs if r.get("conclusion") in {"failure", "timed_out", "cancelled", "action_required"}]
    pending = any(r["status"] != "completed" for r in runs) or legacy.get("state") == "pending" and legacy.get("statuses")
    ci_state = "failing" if failed else "pending" if pending else "passing" if (runs or legacy.get("statuses")) else "none"
    return {
        "number": number,
        "title": pr["title"][:90],
        "draft": pr["draft"],
        "mergeable_state": pr.get("mergeable_state"),
        "additions": pr["additions"],
        "deletions": pr["deletions"],
        "changed_files": pr["changed_files"],
        "comments": pr["comments"] + pr["review_comments"],
        "requested_reviewers": [r["login"] for r in pr.get("requested_reviewers", [])],
        "review_states": latest,
        "ci_state": ci_state,
        "ci_failed_checks": failed[:5],
    }


TOOL_FUNCTIONS = {
    "list_open_pull_requests": list_open_pull_requests,
    "get_pull_request_details": get_pull_request_details,
}

TOOL_SPECS = [
    {
        "name": "list_open_pull_requests",
        "description": "List open pull requests of a repository, oldest-updated first.",
        "parameters": {
            "type": "object",
            "properties": {
                "repo": {"type": "string", "description": "owner/name, for example getsentry/sentry-python"},
                "limit": {"type": "integer", "description": "How many to list, 1 to 20"},
            },
            "required": ["repo"],
        },
    },
    {
        "name": "get_pull_request_details",
        "description": "Get size, review state and CI state for one pull request.",
        "parameters": {
            "type": "object",
            "properties": {
                "repo": {"type": "string", "description": "owner/name"},
                "number": {"type": "integer", "description": "Pull request number"},
            },
            "required": ["repo", "number"],
        },
    },
]
