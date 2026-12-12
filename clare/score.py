"""Label-free reliability scores for K sampled answers to one question.

For question i with K sampled answers, each answer k makes a set of claims,
each identified by a claim key ``concept::state`` (concepts come from
clustering the claims of all K answers, see ``clare.claims``).

CLARE (CLaim-level Agreement for label-free Reliability Estimation):

    p_i(r)  = share of the K answers that make claim r              (prevalence)
    A_i(c)  = 1 - H_i(c) / log|S_i(c)|                               (agreement)
              where H_i(c) is the entropy of the state each answer gives
              concept c, "not mentioned" included as a state, and S_i(c) the
              set of observed states (A = 1 when only one state is observed)
    u_i(r)  = (p_i(r) + A_i(c(r))) / 2
    R_ik    = mean of u_i(r) over the claims r of answer k (0.5 if it has none)

Semantic entropy (SE) as a confidence, M_ik = share of the K answers in the
same meaning class as answer k (see ``clare.meaning``).

CLARE+SE: T_ik = (R_ik + M_ik) / 2.

Claim self-consistency (SC, an ablation): mean prevalence of answer k's claims.
"""
from __future__ import annotations

from collections import Counter
from typing import Sequence

import numpy as np

NOT_MENTIONED = "NOT_MENTIONED"
EMPTY_SCORE = 0.5


def split_key(key: str) -> tuple[str, str]:
    concept, _, state = str(key).partition("::")
    return concept, state


def concept_agreement(claim_keys: Sequence[Sequence[str]]) -> dict[str, float]:
    """A_i(c) for every concept asserted by at least one of the K answers.

    Each answer contributes one state per concept: the state it asserts, the
    sorted '+'-joined states if it asserts several, or NOT_MENTIONED.
    """
    k = len(claim_keys)
    per_answer = [set(keys) for keys in claim_keys]
    concepts = sorted({split_key(key)[0] for keys in per_answer for key in keys})
    agreement = {}
    for concept in concepts:
        counts = Counter(
            "+".join(sorted(split_key(key)[1] for key in keys if split_key(key)[0] == concept)) or NOT_MENTIONED
            for keys in per_answer)
        if len(counts) <= 1:
            agreement[concept] = 1.0
            continue
        p = np.asarray(list(counts.values()), dtype=float) / k
        agreement[concept] = 1.0 - float(-(p * np.log(p)).sum() / np.log(len(counts)))
    return agreement


def claim_scores(claim_keys: Sequence[Sequence[str]]) -> dict[str, list[float]]:
    """CLARE (R) and claim self-consistency (SC) for each of the K answers.

    claim_keys: for each answer, its claim keys ("concept::state").
    """
    k = len(claim_keys)
    if k == 0:
        return {"R": [], "SC": []}
    per_answer = [set(keys) for keys in claim_keys]
    keys = sorted(set().union(*per_answer))
    prevalence = {key: sum(key in a for a in per_answer) / k for key in keys}
    agreement = concept_agreement(claim_keys)
    unit = {key: (prevalence[key] + agreement[split_key(key)[0]]) / 2 for key in keys}
    r, sc = [], []
    for answer in per_answer:
        if answer:
            r.append(float(np.mean([unit[key] for key in answer])))
            sc.append(float(np.mean([prevalence[key] for key in answer])))
        else:
            r.append(EMPTY_SCORE)
            sc.append(EMPTY_SCORE)
    return {"R": r, "SC": sc}


def semantic_entropy_scores(meaning_classes: Sequence) -> list[float]:
    """M_ik: share of the K answers in the same meaning class as answer k."""
    k = len(meaning_classes)
    counts = Counter(meaning_classes)
    return [counts[c] / k for c in meaning_classes]


def question_scores(claim_keys: Sequence[Sequence[str]], meaning_classes: Sequence) -> dict[str, list[float]]:
    """All scores of one question's K answers: R (CLARE), M (SE), T (CLARE+SE), SC."""
    if len(claim_keys) != len(meaning_classes):
        raise ValueError(f"{len(claim_keys)} answers with claims but {len(meaning_classes)} meaning classes")
    out = claim_scores(claim_keys)
    out["M"] = semantic_entropy_scores(meaning_classes)
    out["T"] = [(r + m) / 2 for r, m in zip(out["R"], out["M"])]
    return out
