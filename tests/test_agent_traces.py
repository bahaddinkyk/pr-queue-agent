"""Offline tests: a scripted model and a stubbed GitHub client prove that the
agent loop produces the exact Sentry span tree we rely on in the dashboard."""
import json
import sys
from pathlib import Path

import pytest
import sentry_sdk
from sentry_sdk.transport import Transport

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import agent  # noqa: E402
import tools  # noqa: E402
from agent import ModelTurn  # noqa: E402


class Capture(Transport):
    def __init__(self, options=None):
        super().__init__(options)
        self.spans = []

    def capture_envelope(self, envelope):
        for item in envelope.items:
            if item.type == "span":
                self.spans.extend(item.payload.json["items"])

    def flush(self, *a, **k):
        pass


@pytest.fixture
def capture():
    cap = Capture()
    sentry_sdk.init(dsn="https://k@o1.ingest.sentry.io/1", traces_sample_rate=1.0, transport=cap,
                    data_collection={"gen_ai": {"inputs": True, "outputs": True}})
    yield cap
    sentry_sdk.flush()


class ScriptedModel:
    name = "gemini-test"

    def __init__(self, turns):
        self.turns = list(turns)

    def user_message(self, text):
        return {"role": "user", "text": text}

    def tool_results_message(self, results):
        return {"role": "tool", "results": results}

    def generate(self, history):
        return self.turns.pop(0)


def turn(text="", calls=(), tin=100, tout=20):
    return ModelTurn(text=text, tool_calls=list(calls), model="gemini-test-001",
                     input_tokens=tin, output_tokens=tout, response_id="r1", raw_parts={"calls": list(calls)})


def attrs(span):
    return {k: v["value"] for k, v in span["attributes"].items()}


def ops(cap):
    return [attrs(s).get("sentry.op") for s in cap.spans]


def test_happy_path_span_tree(capture, monkeypatch):
    monkeypatch.setitem(tools.TOOL_FUNCTIONS, "list_open_pull_requests",
                        lambda repo, limit=10: {"repo": repo, "count": 1, "pull_requests": [{"number": 7}]})
    monkeypatch.setitem(agent.TOOL_FUNCTIONS, "list_open_pull_requests", tools.TOOL_FUNCTIONS["list_open_pull_requests"])
    model = ScriptedModel([
        turn(calls=[{"name": "list_open_pull_requests", "args": {"repo": "a/b"}}]),
        turn(text="#7 is stale: ask the author to rebase."),
    ])
    report, stats = agent.triage("a/b", model)
    sentry_sdk.flush()

    assert report.startswith("#7")
    assert stats.model_calls == 2 and stats.tool_calls == 1 and stats.tool_errors == 0
    assert stats.input_tokens == 200 and stats.output_tokens == 40
    assert sorted(ops(capture)) == ["gen_ai.chat", "gen_ai.chat", "gen_ai.execute_tool", "gen_ai.invoke_agent"]

    by_op = {}
    for s in capture.spans:
        by_op.setdefault(attrs(s)["sentry.op"], []).append(s)
    root = by_op["gen_ai.invoke_agent"][0]
    assert attrs(root)["gen_ai.agent.name"] == agent.AGENT_NAME
    assert attrs(root)["gen_ai.usage.input_tokens"] == 200
    for child in by_op["gen_ai.chat"] + by_op["gen_ai.execute_tool"]:
        assert child["parent_span_id"] == root["span_id"], "model/tool spans must nest under the agent span"
    chat = by_op["gen_ai.chat"][0]
    assert attrs(chat)["gen_ai.request.model"] == "gemini-test"
    assert attrs(chat)["gen_ai.response.model"] == "gemini-test-001"
    assert attrs(chat)["gen_ai.usage.input_tokens"] == 100
    tool = by_op["gen_ai.execute_tool"][0]
    assert attrs(tool)["gen_ai.tool.name"] == "list_open_pull_requests"
    assert json.loads(attrs(tool)["gen_ai.tool.call.arguments"]) == {"repo": "a/b"}
    assert tool["status"] == "ok"


def test_tool_failure_is_traced_and_model_recovers(capture, monkeypatch):
    def boom(repo, limit=10):
        raise tools.ToolError("GitHub rate limit reached")
    monkeypatch.setitem(agent.TOOL_FUNCTIONS, "list_open_pull_requests", boom)
    model = ScriptedModel([
        turn(calls=[{"name": "list_open_pull_requests", "args": {"repo": "a/b"}}]),
        turn(text="Could not read the queue: rate limited."),
    ])
    report, stats = agent.triage("a/b", model)
    sentry_sdk.flush()

    assert stats.tool_errors == 1
    tool = next(s for s in capture.spans if attrs(s)["sentry.op"] == "gen_ai.execute_tool")
    assert tool["status"] == "error"
    assert attrs(tool)["error.type"] == "ToolError"
    assert "rate limit" in attrs(tool)["gen_ai.tool.call.result"]
    assert "rate limited" in report


def test_unknown_tool_and_bad_arguments_do_not_crash(capture):
    model = ScriptedModel([
        turn(calls=[{"name": "delete_everything", "args": {}},
                    {"name": "get_pull_request_details", "args": {"repo": "a/b"}}]),  # missing number
        turn(text="done"),
    ])
    report, stats = agent.triage("a/b", model)
    assert report == "done"
    assert stats.tool_calls == 2 and stats.tool_errors == 2


def test_step_limit_marks_agent_span_as_error(capture, monkeypatch):
    monkeypatch.setitem(agent.TOOL_FUNCTIONS, "list_open_pull_requests", lambda repo, limit=10: {"count": 0})
    loop = [turn(calls=[{"name": "list_open_pull_requests", "args": {"repo": "a/b"}}]) for _ in range(3)]
    report, stats = agent.triage("a/b", ScriptedModel(loop), max_steps=3)
    sentry_sdk.flush()
    assert "step limit" in report
    root = next(s for s in capture.spans if attrs(s)["sentry.op"] == "gen_ai.invoke_agent")
    assert root["status"] == "error" and attrs(root)["error.type"] == "StepLimitReached"
