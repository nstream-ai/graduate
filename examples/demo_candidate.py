#!/usr/bin/env python3
"""A SCRIPTED stand-in for a cheaper model, for examples/demo_traces.jsonl. Not a model.

It looks orders up correctly and always gives the same cancellation reason, so the card shows
both outcomes: lookups and replies certify, cancellations do not.
    python examples/demo_candidate.py            # serves http://localhost:8000/v1
"""

from __future__ import annotations

import json
import re
import sys
from http.server import ThreadingHTTPServer

import mock_candidate


def answer(body: dict) -> dict:
    messages = body.get("messages") or [{}]
    last = messages[-1]
    asked = " ".join(m.get("content") or "" for m in messages if m.get("role") == "user")
    found = re.search(r"#W\d+", asked)
    if last.get("role") != "user" or not found:
        return {"role": "assistant", "content": "Here is the update."}
    oid = found.group(0)
    if last.get("content", "").startswith("Yes"):
        name, args = "cancel_order", {"order_id": oid, "reason": "no longer needed"}
    else:
        name, args = "get_order", {"order_id": oid}
    fn = {"name": name, "arguments": json.dumps(args)}
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [{"id": "call_0", "type": "function", "function": fn}],
    }


if __name__ == "__main__":
    mock_candidate.answer = answer
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    print(f"demo candidate on http://localhost:{port}/v1 (Ctrl-C to stop)")
    ThreadingHTTPServer(("127.0.0.1", port), mock_candidate.Handler).serve_forever()
