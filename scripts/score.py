#!/usr/bin/env python3
"""Step 3: label-free reliability scores for every sampled answer.

Input: output of extract_claims.py. Output: the same records with
  "meaning_classes": [class of each answer, for semantic entropy],
  "scores": {"R": [...], "M": [...], "T": [...], "SC": [...]}   (one value per answer)
R = CLARE, M = semantic entropy as a confidence, T = CLARE+SE, SC = claim
self-consistency. Higher = more reliable. No labels or training needed.

Meaning classes: final answers for multiple-choice / closed questions,
bidirectional entailment (DeBERTa-large-MNLI) for open-ended ones. The type
comes from each record's "answer_type" ("mcq" or "open"), else --answer-type.

  python scripts/score.py --input claims.jsonl --output scores.jsonl --answer-type open
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from clare.io import read_jsonl, write_jsonl  # noqa: E402
from clare.meaning import Entailment, mcq_classes, open_classes  # noqa: E402
from clare.score import question_scores  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--answer-type", choices=["mcq", "open"], default=None,
                    help="for records without an 'answer_type' field")
    ap.add_argument("--nli-model", default="microsoft/deberta-large-mnli")
    ap.add_argument("--meaning-classes", default=None,
                    help="optional JSON {id: [class per answer]} computed elsewhere")
    args = ap.parse_args()

    records = read_jsonl(args.input)
    given = json.loads(Path(args.meaning_classes).read_text()) if args.meaning_classes else {}
    nli = None
    for record in records:
        kind = record.get("answer_type") or args.answer_type
        qid = str(record["id"])
        if qid in given:
            classes = given[qid]
        elif kind == "mcq":
            classes = mcq_classes(record["answers"])
        elif kind == "open":
            nli = nli or Entailment(args.nli_model)
            classes = open_classes(record["question"], record["answers"], nli)
        else:
            raise SystemExit(f"id={qid}: no answer_type; pass --answer-type mcq|open")
        keys = [[c["key"] for c in claims] for claims in record["claims"]]
        record["meaning_classes"] = classes
        record["scores"] = question_scores(keys, classes)
    write_jsonl(args.output, records)
    print(f"scored {len(records)} questions -> {args.output}")


if __name__ == "__main__":
    main()
