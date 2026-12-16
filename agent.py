"""PR queue triage agent, fully traced with Sentry Agent Tracing.

The agent answers one question: "which pull requests in this repository need a
human today, and why?" It calls GitHub tools through a model (Gemini) in a loop.
Every agent run, model call and tool call becomes a Sentry span so a slow or
wrong run can be debugged from the trace alone.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

import sentry_sdk

from tools import TOOL_FUNCTIONS, TOOL_SPECS, ToolError

AGENT_NAME = "PR Queue Triage Agent"
DEFAULT_MODEL = "gemini-3.5-flash-lite"
MAX_STEPS = 8

SYSTEM_PROMPT = (
    "You triage the pull request queue of one GitHub repository for a maintainer. "
    "Use the tools to look at the open pull requests that have waited longest, then "
    "inspect the three that look most stuck. Finish with a short report of at most "
    "five lines: for each pull request give its number, why it needs a human today "
    "(stale, failing CI, no reviewer, changes requested, huge diff) and one concrete next step. "
    "Never invent numbers; only use what the tools returned."
)


# --------------------------------------------------------------------------- #
# A tiny model interface so the loop can be tested without network access.
# --------------------------------------------------------------------------- #


@dataclass
class ModelTurn:
    text: str
    tool_calls: list[dict[str, Any]]  # [{"name": ..., "args": {...}}]
    model: str
    input_tokens: int
    output_tokens: int
    response_id: str | None = None
    raw_parts: Any = None  # provider-specific content to send back


class Model(Protocol):
    name: str

    def generate(self, history: list[Any]) -> ModelTurn: ...
    def user_message(self, text: str) -> Any: ...
    def tool_results_message(self, results: list[tuple[str, dict]]) -> Any: ...


class GeminiModel:
    """Gemini through the google-genai SDK, with manual function calling."""

    def __init__(self, name: str = DEFAULT_MODEL):
        from google import genai
        from google.genai import types

        self.name = name
        self._types = types
        # One attempt per HTTP request and a hard timeout: the agent's own retry loop (see
        # call_model) is the only retry, so every attempt is visible as its own Sentry span
        # and a stalled provider call can never hold a run for minutes.
        self._client = genai.Client(
            api_key=os.environ["GEMINI_API_KEY"],
            http_options=types.HttpOptions(
                timeout=int(os.environ.get("GEMINI_TIMEOUT_MS", "30000")),
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        )
        declarations = [types.FunctionDeclaration(**spec) for spec in TOOL_SPECS]
        self._config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            tools=[types.Tool(function_declarations=declarations)],
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            temperature=0.2,
        )

    def user_message(self, text: str):
        return self._types.Content(role="user", parts=[self._types.Part(text=text)])

    def tool_results_message(self, results: list[tuple[str, dict]]):
        parts = [self._types.Part.from_function_response(name=n, response=r) for n, r in results]
        return self._types.Content(role="user", parts=parts)

    def generate(self, history: list[Any]) -> ModelTurn:
        resp = self._client.models.generate_content(
            model=self.name, contents=history, config=self._config
        )
        content = resp.candidates[0].content
        calls = [
            {"name": p.function_call.name, "args": dict(p.function_call.args or {})}
            for p in (content.parts or [])
            if p.function_call
        ]
        text = "".join(p.text for p in (content.parts or []) if getattr(p, "text", None))
        usage = resp.usage_metadata
        return ModelTurn(
            text=text,
            tool_calls=calls,
            model=resp.model_version or self.name,
            input_tokens=(usage.prompt_token_count or 0) if usage else 0,
            output_tokens=((usage.candidates_token_count or 0) + (usage.thoughts_token_count or 0)) if usage else 0,
            response_id=resp.response_id,
            raw_parts=content,
        )


# --------------------------------------------------------------------------- #
# Tracing helpers
# --------------------------------------------------------------------------- #


def _jmsg(role: str, text: str) -> str:
    return json.dumps([{"role": role, "parts": [{"type": "text", "content": text}]}])


def _short(value: Any, limit: int = 4000) -> str:
    text = json.dumps(value, default=str)
    return text if len(text) <= limit else text[:limit] + "...<truncated>"


@dataclass
class RunStats:
    steps: int = 0
    model_calls: int = 0
    model_retries: int = 0
    tool_calls: int = 0
    tool_errors: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    model_seconds: float = 0.0
    tool_seconds: float = 0.0
    tools_used: list[str] = field(default_factory=list)


def run_tool(name: str, args: dict[str, Any], stats: RunStats) -> dict:
    """Execute one tool inside a gen_ai.execute_tool span. Errors go back to the model."""
    stats.tool_calls += 1
    stats.tools_used.append(name)
    started = time.perf_counter()
    with sentry_sdk.start_span(
        name=f"execute_tool {name}",
        attributes={
            "sentry.op": "gen_ai.execute_tool",
            "gen_ai.operation.name": "execute_tool",
            "gen_ai.agent.name": AGENT_NAME,
            "gen_ai.tool.name": name,
            "gen_ai.tool.call.arguments": _short(args),
        },
    ) as span:
        try:
            func = TOOL_FUNCTIONS.get(name)
            if func is None:
                raise ToolError(f"unknown tool {name}")
            result = func(**args)
            span.set_attribute("gen_ai.tool.call.result", _short(result))
            return result
        except Exception as exc:  # the model gets the error text and can recover
            stats.tool_errors += 1
            span.status = "error"
            span.set_attribute("error.type", type(exc).__name__)
            span.set_attribute("gen_ai.tool.call.result", _short({"error": str(exc)}))
            sentry_sdk.capture_exception(exc)
            return {"error": f"{type(exc).__name__}: {exc}"}
        finally:
            stats.tool_seconds += time.perf_counter() - started


RETRYABLE_CODES = {429, 500, 502, 503, 504}
MODEL_ATTEMPTS = 4


def _retryable(exc: Exception) -> bool:
    if getattr(exc, "code", None) in RETRYABLE_CODES:
        return True
    return "timeout" in type(exc).__name__.lower()  # httpx ReadTimeout and friends


def call_model(model: Model, history: list[Any], stats: RunStats, prompt_preview: str,
               sleep=None) -> ModelTurn:
    """One model call inside a gen_ai.chat span. The span ends before any tool runs.

    A transient provider error (429/5xx) is retried with backoff. Every attempt gets its
    own span, so a flaky provider shows up in the trace as red chat spans followed by a
    green one instead of disappearing into a single slow call."""
    started = time.perf_counter()
    for attempt in range(1, MODEL_ATTEMPTS + 1):
        try:
            with sentry_sdk.start_span(
                name=f"chat {model.name}",
                attributes={
                    "sentry.op": "gen_ai.chat",
                    "gen_ai.operation.name": "chat",
                    "gen_ai.request.model": model.name,
                    "gen_ai.provider.name": "gcp.gemini",
                    "gen_ai.agent.name": AGENT_NAME,
                    "gen_ai.input.messages": _jmsg("user", prompt_preview),
                    "attempt": attempt,
                },
            ) as span:
                try:
                    turn = model.generate(history)
                except Exception as exc:
                    span.set_attribute("error.type", type(exc).__name__)
                    span.set_attribute("error.code", int(getattr(exc, "code", 0) or 0))
                    raise
                span.set_attribute("gen_ai.response.model", turn.model)
                if turn.response_id:
                    span.set_attribute("gen_ai.response.id", turn.response_id)
                span.set_attribute("gen_ai.usage.input_tokens", turn.input_tokens)
                span.set_attribute("gen_ai.usage.output_tokens", turn.output_tokens)
                out = turn.text or _short(turn.tool_calls)
                span.set_attribute("gen_ai.output.messages", _jmsg("assistant", out))
                span.set_attribute("gen_ai.response.finish_reasons", json.dumps(["tool_calls" if turn.tool_calls else "stop"]))
            break
        except Exception as exc:
            stats.model_retries += 1
            if attempt == MODEL_ATTEMPTS or not _retryable(exc):
                raise
            (sleep or time.sleep)(min(2 ** attempt, 20))
    stats.model_calls += 1
    stats.input_tokens += turn.input_tokens
    stats.output_tokens += turn.output_tokens
    stats.model_seconds += time.perf_counter() - started
    return turn


def triage(repo: str, model: Model, max_steps: int = MAX_STEPS) -> tuple[str, RunStats]:
    """Run the agent on one repository and return (report, stats)."""
    stats = RunStats()
    question = f"Which open pull requests in {repo} need a maintainer today?"
    with sentry_sdk.start_span(
        name=f"invoke_agent {AGENT_NAME}",
        attributes={
            "sentry.op": "gen_ai.invoke_agent",
            "gen_ai.operation.name": "invoke_agent",
            "gen_ai.agent.name": AGENT_NAME,
            "gen_ai.request.model": model.name,
            "gen_ai.system_instructions": json.dumps([{"type": "text", "content": SYSTEM_PROMPT}]),
            "gen_ai.tool.definitions": json.dumps([{"name": t["name"], "description": t["description"]} for t in TOOL_SPECS]),
            "gen_ai.input.messages": _jmsg("user", question),
            "repo": repo,
        },
    ) as agent_span:
        history = [model.user_message(question)]
        report = ""
        for step in range(max_steps):
            stats.steps = step + 1
            turn = call_model(model, history, stats, question if step == 0 else f"step {step + 1}: continue with tool results")
            if not turn.tool_calls:
                report = turn.text.strip()
                break
            history.append(turn.raw_parts)
            results = [(c["name"], run_tool(c["name"], c["args"], stats)) for c in turn.tool_calls]
            history.append(model.tool_results_message(results))
        else:
            report = "(stopped: step limit reached before the model gave a final answer)"
            agent_span.status = "error"
            agent_span.set_attribute("error.type", "StepLimitReached")

        agent_span.set_attribute("gen_ai.output.messages", _jmsg("assistant", report))
        agent_span.set_attribute("gen_ai.usage.input_tokens", stats.input_tokens)
        agent_span.set_attribute("gen_ai.usage.output_tokens", stats.output_tokens)
        agent_span.set_attribute("agent.steps", stats.steps)
        agent_span.set_attribute("agent.tool_calls", stats.tool_calls)
        agent_span.set_attribute("agent.tool_errors", stats.tool_errors)
        agent_span.set_attribute("agent.model_retries", stats.model_retries)
        agent_span.set_attribute("agent.model_seconds", round(stats.model_seconds, 3))
        agent_span.set_attribute("agent.tool_seconds", round(stats.tool_seconds, 3))
    return report, stats


def init_sentry() -> bool:
    """Initialise Sentry with only manual GenAI spans (no duplicate auto spans)."""
    dsn = os.environ.get("SENTRY_DSN")
    if not dsn:
        return False
    from sentry_sdk.integrations.google_genai import GoogleGenAIIntegration

    sentry_sdk.init(
        dsn=dsn,
        traces_sample_rate=1.0,
        environment=os.environ.get("SENTRY_ENVIRONMENT", "demo"),
        release=os.environ.get("SENTRY_RELEASE"),
        disabled_integrations=[GoogleGenAIIntegration()],
        data_collection={"gen_ai": {"inputs": True, "outputs": True}},
    )
    return True


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Triage the pull request queue of a GitHub repository")
    parser.add_argument("repo", help="owner/name, for example getsentry/sentry-python")
    parser.add_argument("--model", default=os.environ.get("GEMINI_MODEL", DEFAULT_MODEL))
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS)
    args = parser.parse_args(argv)

    traced = init_sentry()
    model = GeminiModel(args.model)
    report, stats = triage(args.repo, model, args.max_steps)
    sentry_sdk.flush(timeout=10)

    print(report)
    print(
        f"\n[{stats.steps} steps, {stats.tool_calls} tool calls ({stats.tool_errors} errors), "
        f"{stats.model_retries} model retries, "
        f"{stats.input_tokens} in / {stats.output_tokens} out tokens, "
        f"model {stats.model_seconds:.1f}s, tools {stats.tool_seconds:.1f}s, "
        f"sentry={'on' if traced else 'off'}]"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
