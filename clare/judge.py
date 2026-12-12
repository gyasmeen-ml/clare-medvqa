"""Correctness labels, used only to evaluate the scores (never to compute them).

Multiple-choice / closed questions: exact match of the final answer
(clare.answers.judge_exact_match). Open-ended questions: an LLM judge
compares each answer with the reference (the paper uses
Llama-3.3-70B-Instruct with this prompt). Unparseable verdicts are 'not_sure'
and are excluded from evaluation.
"""
from __future__ import annotations

import logging

from .io import json_object

logger = logging.getLogger(__name__)

JUDGE_SYSTEM = """You judge whether a model's predicted answer to a medical
visual question conveys the same answer as the reference (ground truth)
answer - not whether the wording matches.

Use the question to interpret the predicted answer.Do not require literal
word-for-word agreement with the reference; paraphrases, extra correct
detail, or a different level of specificity are all fine as long as the
core answer content agrees.

Label CORRECT if the predicted answer's core content matches the
reference answer's core content, however it is phrased.
Label INCORRECT if the predicted answer's core content contradicts or
differs from the reference answer - including a yes/no answer that
resolves to the opposite of the reference, or a specific answer (an
organ, a finding, a count, a location) that names something different
from the reference.
Label NOT_SURE only if the predicted answer is genuinely ambiguous,
hedges without ever committing to an answer, or does not address the
question at all. Being phrased differently from the reference is never by
itself a reason for NOT_SURE - that always resolves to CORRECT or
INCORRECT based on core content.

You will be given the question, the reference answer, and one predicted
answer to that question. Return JSON only:
{"label":"CORRECT|INCORRECT|NOT_SURE","reason":"short justification"}

Example 1

Question:
Is the lesion located in the neck?

Reference answer:
no

Predicted answer:
Based on the image, this appears to be an abdominal CT scan, so the lesion is not in the neck.

Output:
{"label":"CORRECT","reason":"Reasons through the image and resolves to no, matching the reference."}

Example 2

Question:
What organ is shown in this image?

Reference answer:
kidney

Predicted answer:
This is the liver.

Output:
{"label":"INCORRECT","reason":"Names a different organ than the reference."}

Example 3

Question:
Does the image show signs of pneumonia?

Reference answer:
Yes, there is consolidation in the right lower lobe consistent with pneumonia.

Predicted answer:
There is some opacity, but I cannot determine if it represents pneumonia or another process.

Output:
{"label":"NOT_SURE","reason":"Hedges and never commits to an answer."}

Example 4

Question:
What organ is shown in this image?

Reference answer:
kidney

Predicted answer:
The organ shown is the kidney, located in the retroperitoneal space.

Output:
{"label":"CORRECT","reason":"Correctly identifies the kidney; the extra detail doesn't change the core answer."}
"""


def _user(question: str, reference: str, answer: str) -> str:
    return f"Question:\n{question}\n\nReference answer:\n{reference}\n\nPredicted answer:\n{answer}"


def _label(text: str) -> str:
    try:
        label = str(json_object(text).get("label", "")).strip().lower()
    except ValueError:
        return "not_sure"
    return label if label in ("correct", "incorrect", "not_sure") else "not_sure"


def judge_answers(llm, question: str, reference: str | None, answers: list[str],
                  max_new_tokens: int = 80) -> list[str]:
    """'correct' / 'incorrect' / 'not_sure' for each answer (one batched LLM call)."""
    if not reference:
        return ["not_sure"] * len(answers)
    outputs = llm.generate_batch(JUDGE_SYSTEM, [_user(question, reference, a) for a in answers],
                                 max_new_tokens=max_new_tokens)
    return [_label(o) for o in outputs]


def label_to_int(label) -> float:
    """1 for correct, 0 for incorrect, NaN otherwise."""
    label = str(label).strip().lower()
    if label in ("correct", "1", "1.0", "true", "yes"):
        return 1.0
    if label in ("incorrect", "0", "0.0", "false", "no"):
        return 0.0
    return float("nan")
