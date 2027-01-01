"""The LangSmith preset, on runs shaped like its exports (synthetic)."""

import json

from graduate.ingest import ingest

TOOL = {"type": "function", "function": {"name": "get_order", "parameters": {"type": "object"}}}
CALL = {"id": "c1", "name": "get_order", "args": {"id": "A1"}}


def serialised(cls, **kwargs):
    return {"lc": 1, "type": "constructor", "id": ["langchain", "schema", "messages", cls],
            "kwargs": kwargs}  # fmt: skip


def llm_run(trace, start, history, answer, thread="t1", **more):
    return {
        "id": f"{trace}-llm-{start}",
        "trace_id": trace,
        "session_id": "the-tracing-project",
        "run_type": "llm",
        "start_time": start,
        "inputs": {"messages": [history]},
        "outputs": {"generations": [[{"message": answer}]]},
        "extra": {
            "metadata": {"thread_id": thread, "ls_model_name": "big-model"},
            "invocation_params": {"tools": [TOOL]},
        },
        **more,
    }


def read(tmp_path, runs, **kwargs):
    path = tmp_path / "runs.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in runs))
    return list(ingest(path, "langsmith", **kwargs))


def test_a_thread_across_traces_is_one_conversation(tmp_path):
    system = serialised("SystemMessage", content="You help with orders.")
    ask = serialised("HumanMessage", content="where is A1?")
    call = serialised("AIMessage", content="", tool_calls=[CALL])
    result = serialised("ToolMessage", content="shipped", tool_call_id="c1")
    reply = serialised("AIMessage", content="It has shipped.")
    runs = [
        llm_run("a", "2027-01-01T10:00:00", [system, ask], call, prompt_tokens=50),
        {"id": "tool", "trace_id": "a", "run_type": "tool", "inputs": {}, "outputs": {}},
        llm_run("b", "2027-01-01T10:01:00", [system, ask, call, result], reply,
                prompt_tokens=80, completion_tokens=7),
    ]  # fmt: skip
    [s] = read(tmp_path, runs)
    assert s.session_id == "t1" and s.system == "You help with orders."
    assert [t.name for t in s.tools] == ["get_order"]
    assert len(s.calls) == 2
    assert s.call_tool_calls(s.calls[0])[0].arguments == {"id": "A1"}
    assert s.calls[1].usage.input_tokens == 80 and s.calls[1].usage.output_tokens == 7


def test_openai_shaped_runs_and_graph_nodes(tmp_path):
    history = [{"role": "user", "content": "hi"}]
    answer = {"choices": [{"message": {"role": "assistant", "content": "hello"}}]}
    runs = []
    for node in ("router", "worker"):
        run = llm_run("a", "2027-01-01T10:00:00", [], None)
        run["inputs"], run["outputs"] = {"messages": history}, answer
        run["extra"]["metadata"]["langgraph_node"] = node
        runs.append(run)
    out = read(tmp_path, runs)
    assert sorted(s.session_id for s in out) == ["t1/router", "t1/worker"]
    assert {s.agent_node for s in out} == {"router", "worker"}


def test_limit_counts_conversations_and_failed_runs_are_left_out(tmp_path):
    ask = {"type": "human", "data": {"content": "hi"}}
    answer = {"type": "ai", "data": {"content": "hello"}}
    runs = [llm_run(x, "2027-01-01", [ask], answer, thread=x) for x in ("a", "b", "c")]
    runs[0]["error"] = "timeout"
    assert [s.session_id for s in read(tmp_path, runs, limit=2)] == ["b"]
