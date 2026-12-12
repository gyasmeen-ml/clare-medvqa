"""JSONL helpers and lenient JSON parsing of model output."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterable


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Records of a JSONL file; a truncated last line (an interrupted write) is ignored."""
    with open(path, encoding="utf-8") as handle:
        lines = [line for line in handle if line.strip()]
    records = []
    for i, line in enumerate(lines):
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            if i != len(lines) - 1:
                raise
    return records


def done_ids(path: str | Path) -> set[str]:
    """Ids already written to an output file, for --resume."""
    return {str(r["id"]) for r in read_jsonl(path)} if Path(path).is_file() else set()


def append_jsonl(handle, record: dict[str, Any]) -> None:
    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    handle.flush()


def write_jsonl(path: str | Path, records: Iterable[dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        for record in records:
            append_jsonl(handle, record)


def json_object(text: str) -> dict[str, Any]:
    """Parse a JSON object even if the model wrapped it in prose or code fences."""
    text = text.strip().replace("```json", "").replace("```", "")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            raise ValueError(f"no JSON object in model output: {text[:300]}")
        return json.loads(match.group(0))
