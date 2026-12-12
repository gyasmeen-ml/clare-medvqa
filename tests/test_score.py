"""Unit tests of the scores on hand-computed examples (no models needed).

  python -m pytest tests
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from clare.answers import final_answer, judge_exact_match  # noqa: E402
from clare.metrics import auroc, within_question_auroc  # noqa: E402
from clare.score import claim_scores, concept_agreement, question_scores  # noqa: E402


def test_unanimous_answers_score_one():
    keys = [["effusion::present"]] * 4
    out = question_scores(keys, ["yes"] * 4)
    assert out["R"] == [1.0] * 4 and out["M"] == [1.0] * 4 and out["T"] == [1.0] * 4


def test_agreement_counts_not_mentioned():
    # two answers say present, one absent, one does not mention the concept
    keys = [["effusion::present"], ["effusion::present"], ["effusion::absent"], []]
    p = [0.5, 0.25, 0.25]
    expected = 1 + sum(x * math.log(x) for x in p) / math.log(3)
    assert math.isclose(concept_agreement(keys)["effusion"], expected)


def test_clare_formula_and_empty_answer():
    keys = [["effusion::present"], ["effusion::present"], ["effusion::absent"], []]
    a = concept_agreement(keys)["effusion"]
    r = claim_scores(keys)["R"]
    assert math.isclose(r[0], (0.5 + a) / 2)
    assert math.isclose(r[2], (0.25 + a) / 2)
    assert r[3] == 0.5  # an answer without claims gets 0.5


def test_clare_separates_unanimous_final_answers():
    # same final answer everywhere (SE saturates), but rationales differ
    consistent = [["ventricles::present"]] * 4
    varied = [["pneumothorax::present", "rib fracture::present"], ["pneumothorax::absent"],
              ["pneumothorax::possible", "effusion::present"], ["pneumothorax::uncertain"]]
    hi = question_scores(consistent, ["yes"] * 4)
    lo = question_scores(varied, ["yes"] * 4)
    assert hi["M"] == lo["M"] == [1.0] * 4
    assert min(hi["R"]) > max(lo["R"])


def test_semantic_entropy_share():
    out = question_scores([[]] * 4, ["a", "a", "b", "a"])
    assert out["M"] == [0.75, 0.75, 0.25, 0.75]


def test_final_answer_and_exact_match():
    answer = "There is no obvious effusion, but the angle is blunted. Final answer: Yes."
    assert final_answer(answer) == "yes"
    assert judge_exact_match("yes", answer) == "correct"
    assert judge_exact_match("no", answer) == "incorrect"
    assert final_answer("Final answer: (B) MRI") == "b"
    assert judge_exact_match("MRI", "Final answer: B.", answer_letter="B") == "correct"


def test_auroc():
    assert auroc([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1]) == 1.0
    assert auroc([1, 0], [0.5, 0.5]) == 0.5
    assert within_question_auroc(["a", "a", "b", "b"], [1, 0, 1, 0], [0.9, 0.1, 0.2, 0.8]) == 0.5
