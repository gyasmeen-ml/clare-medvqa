"""Meaning classes of K sampled answers, for semantic entropy (SE).

Multiple-choice / closed questions: answers with the same final answer
(normalised text, or option letter) are one class.

Open-ended questions: bidirectional entailment (Kuhn et al., 2023; Farquhar
et al., 2024). In sample order, an answer joins the first class whose
representative it entails and is entailed by, judged by an NLI model on
"<question stem> <final answer>" pairs; otherwise it starts a new class.
Answers with identical normalised final answers share a class without a
model call.
"""
from __future__ import annotations

from typing import Sequence

from .answers import final_answer, final_answer_segment


def mcq_classes(answers: Sequence[str]) -> list[str]:
    return [final_answer(a) for a in answers]


class Entailment:
    """NLI model with a pair cache (default: microsoft/deberta-large-mnli)."""

    def __init__(self, model_id: str = "microsoft/deberta-large-mnli", device: str | None = None,
                 batch_size: int = 32):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        if device is None:
            device = "cuda" if torch.cuda.is_available() else (
                "mps" if torch.backends.mps.is_available() else "cpu")
        self.device = device
        self.batch_size = batch_size
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_id).eval().to(device)
        labels = {v.lower(): k for k, v in self.model.config.id2label.items()}
        self.entailment_label = labels["entailment"]
        self.cache: dict[tuple[str, str], bool] = {}

    def entails(self, pairs: list[tuple[str, str]]) -> list[bool]:
        todo = [p for p in dict.fromkeys(pairs) if p not in self.cache]
        for i in range(0, len(todo), self.batch_size):
            chunk = todo[i:i + self.batch_size]
            enc = self.tokenizer([a for a, _ in chunk], [b for _, b in chunk], padding=True,
                                 truncation=True, max_length=256, return_tensors="pt").to(self.device)
            with self.torch.no_grad():
                pred = self.model(**enc).logits.argmax(-1).tolist()
            self.cache.update({p: x == self.entailment_label for p, x in zip(chunk, pred)})
        return [self.cache[p] for p in pairs]


def open_classes(question: str, answers: Sequence[str], nli: Entailment) -> list[int]:
    stem = question.split("Options:")[0].strip()
    texts = [final_answer_segment(a).strip() or a.strip() for a in answers]
    norms = [final_answer(a) for a in answers]
    representatives: list[int] = []
    classes: list[int] = []
    for s, (text, norm) in enumerate(zip(texts, norms)):
        assigned = next((c for c, r in enumerate(representatives) if norms[r] == norm), None)
        if assigned is None and representatives:
            pairs = []
            for r in representatives:
                a, b = f"{stem} {texts[r]}", f"{stem} {text}"
                pairs += [(a, b), (b, a)]
            ok = nli.entails(pairs)
            assigned = next((c for c in range(len(representatives)) if ok[2 * c] and ok[2 * c + 1]), None)
        if assigned is None:
            representatives.append(s)
            assigned = len(representatives) - 1
        classes.append(assigned)
    return classes
