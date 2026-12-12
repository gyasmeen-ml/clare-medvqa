#!/usr/bin/env python3
"""Step 2: extract atomic claims from every sampled answer and cluster them
into concepts per question.

Input: output of sample_answers.py. Output: the same records with
"claims": one list per answer of
  {"claim", "concept", "state", "type", "role", "image_groundability", "key"}
where "key" = "concept::state" is what the scores use. Resumable.

  python scripts/extract_claims.py --input sampled.jsonl --output claims.jsonl
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from clare.claims import ConceptClusterer, cluster_claims, extract_claims  # noqa: E402
from clare.io import append_jsonl, done_ids, read_jsonl  # noqa: E402
from clare.models import TextLLM  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--text-llm", default="Qwen/Qwen2.5-3B-Instruct", help="claim extractor (greedy)")
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--embedding-model", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--threshold", type=float, default=0.7, help="cosine similarity to join a concept (gamma)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--embedding-device", default="cpu")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    records = read_jsonl(args.input)
    done = done_ids(args.output) if args.resume else set()
    todo = [r for r in records if str(r["id"]) not in done]
    print(f"{len(todo)} of {len(records)} questions to extract with {args.text_llm}", flush=True)
    llm = TextLLM(args.text_llm, args.device)
    clusterer = ConceptClusterer(args.embedding_model, args.threshold, args.embedding_device)
    with open(args.output, "a" if args.resume else "w", encoding="utf-8") as out:
        for n, record in enumerate(todo, 1):
            raw = [extract_claims(llm, record["question"], a, args.max_new_tokens) for a in record["answers"]]
            clustered = cluster_claims(raw, clusterer)
            record["claims"] = [[{**asdict(c), "key": c.key} for c in claims] for claims in clustered]
            append_jsonl(out, record)
            if n % 25 == 0:
                print(f"  {n}/{len(todo)}", flush=True)


if __name__ == "__main__":
    main()
