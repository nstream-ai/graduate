"""Converters from agent-trace formats to trajectory schema v0.3."""

from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from graduate.core import Session
from graduate.ingest.catalog import CatalogReport, audit
from graduate.ingest.converters.hermes import convert_sharegpt
from graduate.ingest.converters.openai_chat import convert_messages
from graduate.ingest.io import read_records, read_sessions, write_sessions
from graduate.ingest.presets import GROUPERS, PRESETS
from graduate.ingest.repair import parse_arguments, strip_template_tokens, tool_call_from_text
from graduate.ingest.validate import IngestReport, report


def ingest(
    path: str | Path, preset: str, source: str | None = None, limit: int | None = None
) -> Iterator[Session]:
    """Convert every record of `path` with a named preset (see `PRESETS`)."""
    convert = PRESETS[preset]
    src = source or f"{preset}:{Path(path).name}"
    records: Iterable[dict[str, Any]]
    if preset in GROUPERS:  # the limit counts conversations, so group before cutting
        records = GROUPERS[preset](read_records(path))[:limit]
    else:
        records = read_records(path, limit)
    for rec in records:
        out = convert(rec, src)
        yield from out if isinstance(out, list) else [out]


__all__ = [
    "PRESETS",
    "CatalogReport",
    "IngestReport",
    "audit",
    "convert_messages",
    "convert_sharegpt",
    "ingest",
    "parse_arguments",
    "read_records",
    "read_sessions",
    "report",
    "strip_template_tokens",
    "tool_call_from_text",
    "write_sessions",
]
