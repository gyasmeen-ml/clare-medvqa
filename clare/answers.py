"""Parsing a sampled answer's final answer, and exact-match correctness for
multiple-choice / closed questions."""
from __future__ import annotations

import re

FINAL_MARKER = re.compile(r"final\s+answer\s*(?:is)?\s*[:\-]?", re.IGNORECASE)
LETTER = re.compile(r"^\(?([a-e])\)?(?:[\s.:)]|$)")


def normalize(text: str) -> str:
    text = str(text).lower().strip()
    text = re.sub(r"[^\w\s]", "", text)
    return re.sub(r"\s+", " ", text)


def final_answer_segment(answer: str) -> str:
    """The text after the last "Final answer:" marker (required by the VLM
    prompt), or the whole answer if there is none."""
    markers = list(FINAL_MARKER.finditer(answer))
    return answer[markers[-1].end():] if markers else answer


def final_answer(answer: str) -> str:
    """Normalised final answer; an option letter (a-e) if the answer starts with one.
    Used as the meaning class of multiple-choice / closed answers."""
    norm = normalize(final_answer_segment(str(answer)))
    match = LETTER.match(norm)
    return match.group(1) if match else norm


def answer_is_correct(reference: str, committed: str) -> bool:
    """Normalised exact match, or the reference as a whole word/phrase inside
    the committed answer."""
    ref, got = normalize(reference), normalize(committed)
    if not ref:
        return False
    return ref == got or bool(re.search(r"\b" + re.escape(ref) + r"\b", got))


def answer_letter_matches(letter: str, committed: str) -> bool:
    """Does the committed answer select option `letter` ("B", "(B)", "B.", ...)?"""
    letter = str(letter).strip()
    if not letter:
        return False
    pattern = r"(?<![A-Za-z0-9])\(?" + re.escape(letter) + r"\)?[.:)]?(?![A-Za-z0-9])"
    return bool(re.search(pattern, committed, flags=re.IGNORECASE))


def judge_exact_match(reference: str | None, answer: str, answer_letter: str | None = None) -> str:
    """'correct' / 'incorrect' from the final answer only; 'not_sure' without a reference."""
    if not reference:
        return "not_sure"
    committed = final_answer_segment(answer)
    if answer_is_correct(reference, committed):
        return "correct"
    if answer_letter and answer_letter_matches(answer_letter, committed):
        return "correct"
    return "incorrect"
