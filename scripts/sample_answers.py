#!/usr/bin/env python3
"""Step 1: sample K answers from a VLM for every question.

Input JSONL, one question per line:
  {"id": "q1", "image": "path/to/image.png", "question": "Is there a fracture?",
   "answer": "yes", "answer_letter": null, "answer_type": "mcq"}
("answer", "answer_letter" and "answer_type" are only needed for evaluation.)

Output: the same records with "answers": [K sampled answers]. Resumable.

  python scripts/sample_answers.py --input cases.jsonl --output sampled.jsonl \\
      --vlm google/medgemma-4b-it --samples 10
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image  # noqa: E402

from clare.io import append_jsonl, done_ids, read_jsonl  # noqa: E402
from clare.models import VisionLanguageModel  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--vlm", default="google/medgemma-4b-it")
    ap.add_argument("--samples", type=int, default=10, help="K")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-new-tokens", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    cases = read_jsonl(args.input)
    done = done_ids(args.output) if args.resume else set()
    todo = [c for c in cases if str(c["id"]) not in done]
    print(f"{len(todo)} of {len(cases)} questions to sample with {args.vlm}", flush=True)
    vlm = VisionLanguageModel(args.vlm, args.device)
    with open(args.output, "a" if args.resume else "w", encoding="utf-8") as out:
        for n, case in enumerate(todo, 1):
            image = Image.open(case["image"]).convert("RGB")
            answers = vlm.sample_batch(image, case["question"], args.temperature, args.max_new_tokens,
                                       k=args.samples, seed=args.seed)
            append_jsonl(out, {**case, "answers": answers})
            if n % 25 == 0:
                print(f"  {n}/{len(todo)}", flush=True)


if __name__ == "__main__":
    main()
