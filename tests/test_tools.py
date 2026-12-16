import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tools  # noqa: E402


def fake_get(routes):
    def _get(path, params=None):
        return routes[path]
    return _get


PR = {"title": "Add thing", "draft": False, "mergeable_state": "blocked", "additions": 900, "deletions": 20,
      "changed_files": 31, "comments": 2, "review_comments": 3, "requested_reviewers": [{"login": "kim"}],
      "head": {"sha": "abc"}}


def test_failing_ci_and_changes_requested(monkeypatch):
    monkeypatch.setattr(tools, "_get", fake_get({
        "/repos/o/r/pulls/5": PR,
        "/repos/o/r/pulls/5/reviews": [
            {"user": {"login": "kim"}, "state": "COMMENTED"},
            {"user": {"login": "kim"}, "state": "CHANGES_REQUESTED"},
            {"user": None, "state": "APPROVED"},
        ],
        "/repos/o/r/commits/abc/status": {"state": "success", "statuses": []},
        "/repos/o/r/commits/abc/check-runs": {"check_runs": [
            {"name": "build", "status": "completed", "conclusion": "failure"},
            {"name": "lint", "status": "completed", "conclusion": "success"},
        ]},
    }))
    d = tools.get_pull_request_details("o/r", 5)
    assert d["ci_state"] == "failing" and d["ci_failed_checks"] == ["build"]
    assert d["review_states"] == {"kim": "CHANGES_REQUESTED"}
    assert d["comments"] == 5 and d["requested_reviewers"] == ["kim"]


def test_no_ci_configured(monkeypatch):
    monkeypatch.setattr(tools, "_get", fake_get({
        "/repos/o/r/pulls/5": PR, "/repos/o/r/pulls/5/reviews": [],
        "/repos/o/r/commits/abc/status": {"state": "pending", "statuses": []},
        "/repos/o/r/commits/abc/check-runs": {"check_runs": []},
    }))
    assert tools.get_pull_request_details("o/r", 5)["ci_state"] == "none"


def test_pending_run(monkeypatch):
    monkeypatch.setattr(tools, "_get", fake_get({
        "/repos/o/r/pulls/5": PR, "/repos/o/r/pulls/5/reviews": [],
        "/repos/o/r/commits/abc/status": {"state": "pending", "statuses": []},
        "/repos/o/r/commits/abc/check-runs": {"check_runs": [{"name": "t", "status": "in_progress", "conclusion": None}]},
    }))
    assert tools.get_pull_request_details("o/r", 5)["ci_state"] == "pending"


def test_list_limit_is_clamped(monkeypatch):
    seen = {}
    def _get(path, params=None):
        seen.update(params or {})
        return []
    monkeypatch.setattr(tools, "_get", _get)
    tools.list_open_pull_requests("o/r", 500)
    assert seen["per_page"] == 20
