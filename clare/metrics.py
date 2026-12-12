"""Evaluation of a confidence score against 0/1 correctness labels."""
from __future__ import annotations

from collections import defaultdict
from typing import Sequence

import numpy as np
from scipy.stats import rankdata, spearmanr


def auroc(y: Sequence[int], score: Sequence[float]) -> float:
    """AUROC of the score for correctness (equivalently, of 1 - score for
    detecting errors). NaN if only one class is present."""
    y = np.asarray(y, dtype=int)
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if not n_pos or not n_neg:
        return float("nan")
    ranks = rankdata(np.round(np.asarray(score, dtype=float), 12))  # ties up to float noise
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def within_question_auroc(question: Sequence, y: Sequence[int], score: Sequence[float]) -> float:
    """Share of (correct, incorrect) answer pairs of the same question that the score orders correctly."""
    groups = defaultdict(list)
    for i, q in enumerate(question):
        groups[q].append(i)
    y, score = np.asarray(y, dtype=int), np.asarray(score, dtype=float)
    concordant = pairs = 0.0
    for idx in groups.values():
        n_pos = int(y[idx].sum())
        n_neg = len(idx) - n_pos
        if n_pos and n_neg:
            concordant += auroc(y[idx], score[idx]) * n_pos * n_neg
            pairs += n_pos * n_neg
    return concordant / pairs if pairs else float("nan")


def question_spearman(question: Sequence, y: Sequence[int], score: Sequence[float]) -> float:
    """Spearman rho between a question's mean score and its accuracy over its answers."""
    groups = defaultdict(list)
    for i, q in enumerate(question):
        groups[q].append(i)
    y, score = np.asarray(y, dtype=float), np.asarray(score, dtype=float)
    mean_score = [score[idx].mean() for idx in groups.values()]
    accuracy = [y[idx].mean() for idx in groups.values()]
    return float(spearmanr(mean_score, accuracy).statistic)


def brier(y: Sequence[int], score: Sequence[float]) -> float:
    """Mean squared difference between the raw score, read as P(correct), and the label."""
    y, score = np.asarray(y, dtype=float), np.asarray(score, dtype=float)
    return float(((score - y) ** 2).mean())


def overconfidence(y: Sequence[int], score: Sequence[float]) -> float:
    """Mean score minus accuracy (> 0: the score overstates how often the model is right)."""
    return float(np.mean(score) - np.mean(y))
