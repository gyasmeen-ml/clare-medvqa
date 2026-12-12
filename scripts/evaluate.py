#!/usr/bin/env python3
"""Step 4 (optional): how well the scores flag wrong answers.

Input: one or more JSONL files with "scores" (score.py) and "labels"
(judge_answers.py, or your own: "correct"/"incorrect"/1/0 per answer;
anything else is ignored). Each file is one dataset/answer-type combination.
Prints, per file and as the mean over files: error-detection AUROC (pooled
over answers), within-question AUROC, question-level Spearman rho, Brier
score and mean score minus accuracy, for R (CLARE), M (SE), T (CLARE+SE), SC.

  python scripts/evaluate.py labelled_vqarad_mcq.jsonl labelled_vqarad_open.jsonl
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from clare.io import read_jsonl  # noqa: E402
from clare.judge import label_to_int  # noqa: E402
from clare.metrics import auroc, brier, overconfidence, question_spearman, within_question_auroc  # noqa: E402

SCORES = ["R", "M", "T", "SC"]


def answers_table(path: str) -> pd.DataFrame:
    rows = []
    for record in read_jsonl(path):
        labels = record.get("labels")
        if labels is None:
            raise SystemExit(f"{path}: id={record['id']} has no 'labels'; run judge_answers.py first")
        for s, label in enumerate(labels):
            y = label_to_int(label)
            if np.isfinite(y):
                rows.append({"question": str(record["id"]), "y": int(y),
                             **{name: record["scores"][name][s] for name in SCORES}})
    return pd.DataFrame(rows)


def metrics(df: pd.DataFrame) -> dict:
    out = {"questions": df.question.nunique(), "answers": len(df), "accuracy": df.y.mean()}
    for name in SCORES:
        out[f"AUROC_{name}"] = auroc(df.y, df[name])
        out[f"withinAUROC_{name}"] = within_question_auroc(df.question, df.y, df[name])
        out[f"rho_{name}"] = question_spearman(df.question, df.y, df[name])
        out[f"Brier_{name}"] = brier(df.y, df[name])
        out[f"gap_{name}"] = overconfidence(df.y, df[name])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--output", default=None, help="optional CSV of the per-file table")
    args = ap.parse_args()

    table = pd.DataFrame([{"file": Path(f).name, **metrics(answers_table(f))} for f in args.files]).set_index("file")
    if len(table) > 1:
        table.loc["mean"] = table.mean(numeric_only=True)
    pd.set_option("display.width", 200)
    for metric in ("AUROC", "withinAUROC", "rho", "Brier", "gap"):
        cols = [f"{metric}_{s}" for s in SCORES]
        print(f"\n{metric}")
        print(table[["accuracy"] + cols].rename(columns=dict(zip(cols, SCORES))).round(3).to_string())
    if args.output:
        table.to_csv(args.output)


if __name__ == "__main__":
    main()
