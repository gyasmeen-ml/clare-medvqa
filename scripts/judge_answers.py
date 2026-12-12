#!/usr/bin/env python3
"""Optional: correctness labels for evaluation (the scores never use them).

Adds "labels": ["correct" | "incorrect" | "not_sure", one per answer] using
the reference "answer" (and "answer_letter") of each record. Multiple-choice
/ closed questions are judged by exact match of the final answer; open-ended
ones by an LLM judge (the paper uses meta-llama/Llama-3.3-70B-Instruct).

  python scripts/judge_answers.py --input scores.jsonl --output labelled.jsonl --answer-type mcq
  python scripts/judge_answers.py --input scores.jsonl --output labelled.jsonl --answer-type open \\
      --judge-llm meta-llama/Llama-3.3-70B-Instruct
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from clare.answers import judge_exact_match  # noqa: E402
from clare.io import read_jsonl, write_jsonl  # noqa: E402
from clare.judge import judge_answers  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--answer-type", choices=["mcq", "open"], default=None,
                    help="for records without an 'answer_type' field")
    ap.add_argument("--judge-llm", default="meta-llama/Llama-3.3-70B-Instruct")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    records = read_jsonl(args.input)
    llm = None
    for record in records:
        kind = record.get("answer_type") or args.answer_type
        if kind == "mcq":
            record["labels"] = [judge_exact_match(record.get("answer"), a, record.get("answer_letter"))
                                for a in record["answers"]]
        elif kind == "open":
            if llm is None:
                from clare.models import TextLLM
                llm = TextLLM(args.judge_llm, args.device)
            record["labels"] = judge_answers(llm, record["question"], record.get("answer"), record["answers"])
        else:
            raise SystemExit(f"id={record['id']}: no answer_type; pass --answer-type mcq|open")
    write_jsonl(args.output, records)
    print(f"labelled {len(records)} questions -> {args.output}")


if __name__ == "__main__":
    main()
