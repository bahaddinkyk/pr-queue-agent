# PR Queue Triage Agent

A small tool-calling agent that answers one maintainer question:
**which open pull requests in this repository need a human today, and why?**

It lists the pull requests that have waited longest, inspects the most stuck ones
(size, reviews, CI) through GitHub's API and writes a five-line report with one next
step per pull request. Every agent run, model call and tool call is traced with
**Sentry Agent Tracing**, so a slow, expensive or wrong run can be debugged from the
trace alone.

Built for the Sentry Agent Tracing Challenge. The write-up, with the real traces
(a retired model, 503 responses and a 2.8 minute stall) is on DEV:
[Tracing a PR-triage agent with Sentry](https://dev.to/bahaddin_kayak_836ea7ba58/tracing-a-pr-triage-agent-with-sentry-a-retired-model-a-503-storm-and-a-28-minute-stall-46jf).

## What is traced

| Span op | Name | Key attributes |
| --- | --- | --- |
| `gen_ai.invoke_agent` | `invoke_agent PR Queue Triage Agent` | input and output messages, system instructions, tool definitions, total tokens, steps, tool errors, time split between model and tools |
| `gen_ai.chat` | `chat gemini-3.5-flash-lite` | request and response model, input and output tokens, finish reason |
| `gen_ai.execute_tool` | `execute_tool get_pull_request_details` | arguments, result, error type and error status on failure |

Model spans end before a tool runs, so tool time is never counted as model latency.
Failed tools turn their span red and the error text goes back to the model, which can
recover or explain what it could not read.

## Failure handling

The Gemini client uses a 30 second timeout and no hidden retries. The agent retries
transient errors (HTTP 429/5xx and timeouts) itself, up to four attempts with backoff,
and every attempt is its own `gen_ai.chat` span with an `attempt` number and error code.

In the GitHub Actions workflow a failing repository does not stop the others, but the job
ends red if any run failed, so a broken run cannot pass as a green one.

## Run it

```bash
pip install -r requirements.txt
export GEMINI_API_KEY=...      # Google AI Studio key
export SENTRY_DSN=...          # optional: without it the agent runs untraced
export GITHUB_TOKEN=...        # optional: raises the GitHub rate limit
python agent.py getsentry/sentry-python
```

Tests need no network and no keys: `python -m pytest -q tests`. They run the agent loop
with a scripted model and a Sentry transport that captures spans, and assert the span
tree, parent links, token totals and error handling.

## Files

- `agent.py`: the agent loop, Gemini adapter and Sentry instrumentation
- `tools.py`: the two GitHub tools and their JSON schemas
- `tests/`: offline tests for the tools and the trace structure
- `.github/workflows/run-agent.yml`: runs the agent on a list of repositories
