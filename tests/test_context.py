"""The context check: what a certificate was made from, against newer or paired traces."""

import json

import pytest

from graduate.certify.context import aligned, differences, fingerprint
from graduate.cli import main
from graduate.ingest import convert_messages

TOOL = {"name": "get_order", "parameters": {"type": "object", "properties": {"id": {}}}}
SYSTEM = "You are a support agent.\nToday is 2026-12-01.\nNever refund without approval."


def record(system=SYSTEM, tools=(TOOL,), ask="where is my order?", order="A1", calls=()):
    calls = calls or [{"name": "get_order", "arguments": {"id": order}}]
    return {
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": ask},
            {"role": "assistant", "tool_calls": list(calls)},
        ],
        "tools": list(tools),
    }


def sessions(*records):
    return [
        convert_messages(r["messages"], source="t", session_id=str(i), tools=r["tools"])
        for i, r in enumerate(records)
    ]


def test_same_context_with_a_new_date_is_not_a_change():
    old = fingerprint(sessions(record()))
    new = fingerprint(sessions(record(system=SYSTEM.replace("2026-12-01", "2027-03-15"))))
    assert differences(old, new) == []


def test_a_changed_limit_in_the_prompt_is_a_change():
    old = fingerprint(sessions(record(system=SYSTEM + "\nRefund limit: 500.")))
    new = fingerprint(sessions(record(system=SYSTEM + "\nRefund limit: 5000.")))
    assert differences(old, new) == ["agent: system prompt changed (1 lines added, 1 removed)"]


def test_prompt_tools_skills_and_length_changes_are_named():
    old = fingerprint(sessions(record()))
    changed = {**TOOL, "description": "Look up one order"}
    refund = {"name": "use_skill", "arguments": {"skill": "refunds"}}
    new = fingerprint(
        sessions(
            record(
                system=SYSTEM + "\nOffer a coupon first.",
                tools=(changed, {"name": "use_skill"}),
                ask="x" * 500,
                calls=[refund],
            )
        )
    )
    found = "\n".join(differences(old, new))
    assert "1 lines added, 0 removed" in found
    assert "tools added: use_skill" in found
    assert "tool definitions changed: get_order" in found
    assert "skills not seen before: refunds" in found
    assert "inputs are longer" in found


def test_the_fingerprint_keeps_no_prompt_text():
    assert "refund" not in json.dumps(fingerprint(sessions(record())))


def test_aligned_counts_calls_given_different_context():
    a = sessions(record(), record())
    b = sessions(record(), record(system="You are a support agent.", ask="where is order A1?"))
    assert aligned(a, b) == {"matched": 2, "system prompt": 1, "tools": 0, "history": 1}


def test_check_context_command(tmp_path, capsys):
    old, new = tmp_path / "old.jsonl", tmp_path / "new.jsonl"
    old.write_text(json.dumps({**record(), "id": "1"}) + "\n")
    new.write_text(json.dumps({**record(system="Be brief."), "id": "1"}) + "\n")
    saved = tmp_path / "context.json"
    saved.write_text(json.dumps(fingerprint(sessions(record()))))
    main(["check-context", str(old), "--certified", str(saved)])
    assert "no context differences" in capsys.readouterr().out
    with pytest.raises(SystemExit) as e:
        main(["check-context", str(new), "--certified", str(saved)])
    assert e.value.code == 1
    with pytest.raises(SystemExit) as e:
        main(["check-context", str(old), "--against", str(new)])
    assert e.value.code == 1
    assert "different system prompt: 1" in capsys.readouterr().out
