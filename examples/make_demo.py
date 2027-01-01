#!/usr/bin/env python3
"""Write demo_traces.jsonl: 120 MADE-UP support conversations, enough for a slice to certify.

Synthetic data for showing what a report card looks like. It is not evidence about any model.
    python examples/make_demo.py
"""

from __future__ import annotations

import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOOLS = json.loads((HERE / "traces.jsonl").read_text().splitlines()[0])["tools"]
NAMES = [
    "Asha",
    "Ben",
    "Carla",
    "Dev",
    "Elena",
    "Farid",
    "Grace",
    "Hiro",
    "Ines",
    "Jon",
    "Kavya",
    "Liam",
]
ITEMS = [
    "lamp",
    "kettle",
    "backpack",
    "monitor",
    "chair",
    "blender",
    "jacket",
    "keyboard",
    "camera",
    "tent",
]
REASONS = ["ordered by mistake", "no longer needed", "found it cheaper", "delivery too slow"]
OPENERS = [
    "Hi, I'm {name}. Please cancel order {oid}, the {item}. Reason: {reason}.",
    "{name} here. Can you cancel {oid} ({item})? {reason}.",
    "I want to cancel my {item}, order {oid}, because: {reason}. Thanks, {name}",
]


def call(cid: str, name: str, args: dict) -> dict:
    fn = {"name": name, "arguments": json.dumps(args)}
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"id": cid, "type": "function", "function": fn}],
    }


def conversation(i: int, rng: random.Random) -> dict:
    oid, name, item, reason = (
        f"#W{2000 + i}",
        rng.choice(NAMES),
        rng.choice(ITEMS),
        rng.choice(REASONS),
    )
    status = {"order_id": oid, "status": "pending", "items": [item]}
    messages = [
        {
            "role": "system",
            "content": (
                "You are a customer-support agent for an online shop. "
                "Verify the order before acting."
            ),
        },
        {
            "role": "user",
            "content": rng.choice(OPENERS).format(name=name, oid=oid, item=item, reason=reason),
        },
        call("c1", "get_order", {"order_id": oid}),
        {"role": "tool", "tool_call_id": "c1", "content": json.dumps(status)},
        {"role": "assistant", "content": f"Order {oid} ({item}) is pending. Shall I cancel it?"},
        {"role": "user", "content": "Yes please."},
        call("c2", "cancel_order", {"order_id": oid, "reason": reason}),
        {
            "role": "tool",
            "tool_call_id": "c2",
            "content": json.dumps({"order_id": oid, "status": "cancelled"}),
        },
        {"role": "assistant", "content": f"Done: order {oid} is cancelled."},
    ]
    return {"id": f"demo-{i}", "tools": TOOLS, "messages": messages}


if __name__ == "__main__":
    rng = random.Random(0)
    rows = [json.dumps(conversation(i, rng)) for i in range(120)]
    (HERE / "demo_traces.jsonl").write_text("\n".join(rows) + "\n")
