"""Is a certificate still about the same agent? Compare the context models were given.

A certificate holds for traffic like the traces it was made from. `fingerprint` records what
surrounded each model call (system prompt lines, tool schemas, skills used, input length) and
`differences` says what changed. `aligned` compares two trace files that hold the same
conversations, call by call. Fingerprints keep hashes of prompt lines, never their text.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Iterable, Iterator
from typing import Any

from graduate.core import Call, Session, stable_hash

VERSION = 1
COMMON = 0.5  # a prompt line on at least this share of calls is part of the instructions
ABSENT = 0.1  # and below this share on the other side, it is gone
LONGER = 1.25  # 95th percentile input length this many times the certified one is flagged

# values that change from run to run; other numbers (limits, amounts) are part of the instructions
_VARIABLE = re.compile(
    r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
    r"|\d{4}-\d{2}-\d{2}|\d{1,2}:\d{2}(?::\d{2})?|\d{6,}",
    re.IGNORECASE,
)
_SKILL_ARGS = ("skill", "skill_name", "name", "command")


def _calls(sessions: Iterable[Session]) -> Iterator[tuple[Session, Call, str]]:
    for s in sessions:
        for c in s.calls:
            yield s, c, c.agent_node or s.agent_node or "agent"


def _lines(text: str | None) -> set[str]:
    """Hashes of the prompt's lines, with ids, ISO dates and times masked."""
    masked = (_VARIABLE.sub("0", line.strip()) for line in (text or "").splitlines())
    return {stable_hash(line) for line in masked if line}


def _system(s: Session, c: Call) -> str | None:
    return c.system if c.system is not None else s.system


def _tools(s: Session, c: Call) -> dict[str, str]:
    schemas = c.tools if c.tools is not None else s.tools
    return {t.name: stable_hash(t.model_dump()) for t in schemas}


def _percentile(values: list[int], q: float) -> int:
    return values[min(len(values) - 1, int(q * len(values)))]


def fingerprint(sessions: Iterable[Session]) -> dict[str, Any]:
    nodes: dict[str, dict[str, Any]] = {}
    for s, c, node in _calls(sessions):
        n = nodes.setdefault(
            node, {"lines": Counter(), "tools": {}, "skills": Counter(), "chars": []}
        )
        system = _system(s, c)
        n["lines"].update(_lines(system))
        for name, digest in _tools(s, c).items():
            n["tools"].setdefault(name, set()).add(digest)
        for call in s.call_tool_calls(c):
            if "skill" in call.name.lower():
                args = call.arguments or {}
                used = next((str(args[k]) for k in _SKILL_ARGS if args.get(k)), call.name)
                n["skills"][used] += 1
        n["chars"].append(len(system or "") + sum(len(m.content) for m in s.call_input(c)))
    out = {}
    for node, n in nodes.items():
        chars = sorted(n["chars"])
        out[node] = {
            "calls": len(chars),
            "lines": {k: v / len(chars) for k, v in sorted(n["lines"].items())},
            "tools": {k: sorted(v) for k, v in sorted(n["tools"].items())},
            "skills": dict(sorted(n["skills"].items())),
            "chars_p95": _percentile(chars, 0.95),
        }
    return {"version": VERSION, "nodes": out}


def differences(certified: dict[str, Any], new: dict[str, Any]) -> list[str]:
    """What the new traffic has that the certified traffic did not, per agent node."""
    if certified.get("version") != VERSION:
        raise ValueError("the fingerprint was made by another version; certify again")
    out = []
    for node, b in new["nodes"].items():
        a = certified["nodes"].get(node)
        if a is None:
            out.append(f"{node}: new agent node, nothing was certified for it")
            continue
        added = sum(v >= COMMON and a["lines"].get(k, 0) < ABSENT for k, v in b["lines"].items())
        gone = sum(v >= COMMON and b["lines"].get(k, 0) < ABSENT for k, v in a["lines"].items())
        if added or gone:
            out.append(f"{node}: system prompt changed ({added} lines added, {gone} removed)")
        for label, names in (
            ("tools added", b["tools"].keys() - a["tools"].keys()),
            ("tools removed", a["tools"].keys() - b["tools"].keys()),
            (
                "tool definitions changed",
                {t for t in b["tools"].keys() & a["tools"].keys()
                 if set(b["tools"][t]) - set(a["tools"][t])},
            ),
            ("skills not seen before", b["skills"].keys() - a["skills"].keys()),
        ):  # fmt: skip
            if names:
                out.append(f"{node}: {label}: {', '.join(sorted(names))}")
        if b["chars_p95"] > LONGER * a["chars_p95"]:
            out.append(
                f"{node}: inputs are longer (95th percentile {b['chars_p95']:,} characters, "
                f"certified {a['chars_p95']:,})"
            )
    return out


def _history(s: Session, c: Call) -> str:
    return stable_hash(
        [
            [m.role, m.content, [[t.name, json.dumps(t.arguments, sort_keys=True)]
                                 for t in m.tool_calls]]
            for m in s.call_input(c)
        ]
    )  # fmt: skip


def _actions(s: Session, c: Call) -> list[tuple[str, str]]:
    return [(t.name, json.dumps(t.arguments, sort_keys=True)) for t in s.call_tool_calls(c)]


def aligned(a: Iterable[Session], b: Iterable[Session]) -> dict[str, int]:
    """Calls present in both (same session id and call number): how many were given a different
    system prompt, tool list or history. History is compared only while both sides have made the
    same tool calls so far, since it differs by construction after that."""
    other = {s.session_id: s for s in b}
    out = {"matched": 0, "system prompt": 0, "tools": 0, "history": 0}
    for s in a:
        t = other.get(s.session_id)
        if t is None:
            continue
        same_so_far = True
        for c, d in zip(s.calls, t.calls, strict=False):
            out["matched"] += 1
            out["system prompt"] += _lines(_system(s, c)) != _lines(_system(t, d))
            out["tools"] += _tools(s, c) != _tools(t, d)
            out["history"] += same_so_far and _history(s, c) != _history(t, d)
            same_so_far = same_so_far and _actions(s, c) == _actions(t, d)
    return out
