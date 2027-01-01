"""LangSmith run exports (one run per line, or per-trace files) to sessions.

The export is flat: one record per run. Runs are grouped into conversations by the thread in
their metadata (`session_id`, `thread_id` or `conversation_id`), else by trace. A conversation's
last model run per LangGraph node holds its history, so it gives one session. The run's own
`session_id` field is the tracing project, not a conversation, and is not used.

Messages are read in the LangChain serialised form, the LangChain dict form or the OpenAI form.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from graduate.core import Session, Usage
from graduate.ingest.converters import spans as sp

_ROLES = {"human": "user", "ai": "assistant", "system": "system", "tool": "tool"}
_THREAD_KEYS = ("session_id", "thread_id", "conversation_id")


def _dict(v: Any) -> dict[str, Any]:
    v = sp.value(v)
    return v if isinstance(v, dict) else {}


def _metadata(run: dict[str, Any]) -> dict[str, Any]:
    return _dict(_dict(run.get("extra")).get("metadata"))


def group(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Flat runs (or records holding `runs`) to one `{"id", "runs"}` record per conversation."""
    runs: list[dict[str, Any]] = []
    for r in records:
        stack = list(r["runs"]) if "runs" in r else [r]
        while stack:
            run = stack.pop(0)
            runs.append(run)
            stack.extend(run.get("child_runs") or [])
    threads: dict[str, str] = {}
    for run in runs:
        meta = _metadata(run)
        thread = next((str(meta[k]) for k in _THREAD_KEYS if meta.get(k)), None)
        if thread:
            threads[str(run.get("trace_id") or run.get("id"))] = thread
    out: dict[str, list[dict[str, Any]]] = {}
    for run in runs:
        trace = str(run.get("trace_id") or run.get("id"))
        out.setdefault(threads.get(trace, trace), []).append(run)
    return [{"id": k, "runs": v} for k, v in out.items()]


def _text(content: Any) -> str:
    if isinstance(content, list):
        return "\n".join(
            str(b.get("text") or "") if isinstance(b, dict) else str(b)
            for b in content
            if not isinstance(b, dict) or b.get("type") == "text"
        )
    return sp._text(content)


def _call(c: dict[str, Any]) -> dict[str, Any]:
    fn = c.get("function") or c
    args = fn.get("arguments", fn.get("args", fn.get("input")))
    return {
        "id": c.get("id"),
        "type": "function",
        "function": {"name": fn.get("name"), "arguments": sp._args(args)},
    }


def message(m: Any) -> dict[str, Any]:
    """One message in any of the three forms, as an OpenAI chat message."""
    if not isinstance(m, dict):
        raise ValueError("a message is not an object")
    if "kwargs" in m and "id" in m:  # LangChain serialised: ["...", "messages", "HumanMessage"]
        name = str(m["id"][-1]).removesuffix("Chunk").removesuffix("Message").lower()
        m = {"type": name, **m["kwargs"]}
    elif isinstance(m.get("data"), dict) and "type" in m:
        m = {"type": m["type"], **m["data"]}
    kind = str(m.get("role") or m.get("type") or "").lower()
    role = _ROLES.get(kind, m.get("role") or kind)
    content = m.get("content")
    out: dict[str, Any] = {"role": role, "content": _text(content)}
    if role == "assistant":
        calls = m.get("tool_calls") or (m.get("additional_kwargs") or {}).get("tool_calls")
        if not calls and isinstance(content, list):
            calls = [b for b in content if isinstance(b, dict) and b.get("type") == "tool_use"]
        out["tool_calls"] = [_call(c) for c in calls or []]
    if role == "tool":
        out["tool_call_id"] = m.get("tool_call_id")
        out["name"] = m.get("name")
    return out


def _answer(outputs: dict[str, Any]) -> dict[str, Any] | None:
    gens = outputs.get("generations")
    if gens:
        first = gens[0][0] if isinstance(gens[0], list) else gens[0]
        return message(first["message"]) if first.get("message") else None
    if outputs.get("choices"):
        return message(outputs["choices"][0]["message"])
    if outputs.get("messages"):
        return message(outputs["messages"][-1])
    if outputs.get("role") or outputs.get("type") or outputs.get("kwargs"):
        return message(outputs)
    return None


def _tool(t: dict[str, Any]) -> dict[str, Any]:
    if "input_schema" in t:  # schema under input_schema
        return {**t, "parameters": t["input_schema"]}
    return t


def _int(v: Any) -> int | None:
    return int(v) if isinstance(v, (int, float)) else None


def _session(run: dict[str, Any], sid: str, node: str | None, source: str) -> Session | None:
    inputs, outputs, extra = (_dict(run.get(k)) for k in ("inputs", "outputs", "extra"))
    history = inputs.get("messages")
    if history and isinstance(history[0], list):  # a batch of one
        history = history[0]
    answer = _answer(outputs)
    if not history or answer is None:
        return None
    messages = [message(m) for m in history]
    if inputs.get("system") and not any(m["role"] == "system" for m in messages):
        messages.insert(0, {"role": "system", "content": _text(inputs["system"])})
    tools = (_dict(extra.get("invocation_params")).get("tools")) or inputs.get("tools") or []
    used = outputs.get("usage_metadata") or _dict(outputs.get("llm_output")).get("token_usage")
    used = _dict(used or outputs.get("usage"))
    return sp.session(
        messages,
        [answer],
        source=source,
        session_id=sid,
        tools=[_tool(t) for t in tools],
        system=None,
        agent=node,
        usage=Usage(
            input_tokens=_int(
                used.get("input_tokens", used.get("prompt_tokens", run.get("prompt_tokens")))
            ),
            output_tokens=_int(
                used.get(
                    "output_tokens", used.get("completion_tokens", run.get("completion_tokens"))
                )
            ),
        ),
        meta={"model": _metadata(run).get("ls_model_name")},
    )


def langsmith(r: dict[str, Any], source: str) -> list[Session]:
    """One conversation's runs (see `group`) to a session per LangGraph node."""
    last: dict[str | None, dict[str, Any]] = {}
    models = [x for x in r["runs"] if x.get("run_type") == "llm" and not x.get("error")]
    for run in sorted(models, key=lambda x: str(x.get("start_time") or "")):
        last[_metadata(run).get("langgraph_node")] = run
    out = []
    for node, run in last.items():
        sid = r["id"] if len(last) == 1 else f"{r['id']}/{node}"
        session = _session(run, sid, node, source)
        if session is not None:
            out.append(session)
    return out
