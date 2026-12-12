# CLARE: label-free reliability scores for medical VQA

Code for *Combining claim-level consistency with semantic entropy for
label-free reliability estimation in medical VQA*.

A vision-language model (VLM) can answer a medical question fluently and still
be wrong. This repository scores how much each answer can be trusted, using only
the model's own sampled answers: no labels, no training, no access to the
model's internals. Sample the VLM K times, then:

| Score | What it measures |
|---|---|
| **CLARE** ($R$, CLaim-level Agreement for label-free Reliability Estimation) | Do the K answers make the same *claims* (findings, locations, diagnoses) and agree on their state (present, absent, possible, uncertain)? |
| **SE** ($M$) | Semantic entropy as a confidence: the share of the K answers with the same *final answer* meaning. |
| **CLARE+SE** ($T$) | The average $(R+M)/2$. It was the most consistent error detector in our experiments. |

All scores lie in $[0, 1]$, and higher means more reliable. CLARE still varies when SE
saturates. This is the common case for multiple-choice questions: all K answers pick the
same option, but their rationales disagree.

## Definitions

For question $i$ with answers $k = 1..K$:

1. **Claims.** A text LLM splits each answer into atomic claims, each with a
   concept and a state. Claims of the K answers are clustered into concepts by
   sentence-embedding similarity. Each claim $r$ is identified by the key
   `concept::state`.
2. **Prevalence.** $p_i(r)$ is the share of the K answers that make claim $r$.
3. **Agreement.** $A_i(c) = 1 - H_i(c)/\log|S_i(c)|$. Here $H_i(c)$ is the entropy of the
   state each answer gives concept $c$, counting *not mentioned* as a state, and
   $S_i(c)$ is the set of observed states. $A_i(c) = 1$ if only one state is observed.
4. **Per-claim reliability.** $u_i(r) = \big(p_i(r) + A_i(c(r))\big)/2$.
5. **CLARE.** $R_{ik}$ is the mean of $u_i(r)$ over the claims of answer $k$, or 0.5 if it
   has none.
6. **SE.** $M_{ik}$ is the share of the K answers in the same meaning class as answer $k$:
   - multiple-choice / closed questions: answers with the same final answer form a class;
   - open-ended questions: classes come from bidirectional entailment with DeBERTa-large-MNLI.
7. **CLARE+SE.** $T_{ik} = (R_{ik} + M_{ik})/2$.

The implementation is [`clare/score.py`](clare/score.py), which needs only numpy.

## Install

```bash
pip install -e .            # scores and evaluation (numpy, scipy, pandas)
pip install -e ".[models]"  # + sampling, claim extraction, NLI, LLM judge (torch, transformers, ...)
```

## Use the scores directly

```python
from clare import question_scores

claim_keys = [                      # one list of "concept::state" keys per sampled answer
    ["pneumothorax::present", "rib fracture::present"],
    ["pneumothorax::absent"],
    ["pneumothorax::possible"],
    ["pneumothorax::present"],
]
meaning_classes = ["yes", "yes", "yes", "yes"]   # final answers (or NLI classes)
scores = question_scores(claim_keys, meaning_classes)
# {"R": [...], "M": [1.0, 1.0, 1.0, 1.0], "T": [...], "SC": [...]}
```

## Pipeline

**Input.** One JSON object per line, one per question:

```json
{"id": "q1", "image": "images/q1.png", "question": "Is there a pneumothorax?",
 "answer": "no", "answer_type": "mcq"}
```

- `answer_type`: `mcq` for multiple-choice or closed (e.g. yes/no) questions, `open`
  otherwise.
- `answer` (the reference) and `answer_letter` (for lettered options) are used only by the
  optional evaluation steps.
- For lettered options, put the options in the question after a line `Options:`.

```bash
# 1. K answers per question from the VLM (GPU)
python scripts/sample_answers.py --input cases.jsonl --output sampled.jsonl \
    --vlm google/medgemma-4b-it --samples 10 --temperature 0.7 --max-new-tokens 200

# 2. Claims per answer, clustered into concepts per question (GPU for the extractor)
python scripts/extract_claims.py --input sampled.jsonl --output claims.jsonl \
    --text-llm Qwen/Qwen2.5-3B-Instruct --threshold 0.7

# 3. Scores per answer (no labels needed; Open questions load DeBERTa-large-MNLI)
python scripts/score.py --input claims.jsonl --output scores.jsonl

# Optional: correctness labels and evaluation
python scripts/judge_answers.py --input scores.jsonl --output labelled.jsonl \
    --judge-llm meta-llama/Llama-3.3-70B-Instruct     # exact match for mcq, LLM judge for open
python scripts/evaluate.py labelled.jsonl
```

**What each step adds.** Every step writes the input records back out, with new fields:

| Step | Adds |
|---|---|
| `sample_answers.py` | `answers` (K strings, each ending in `Final answer: ...`) |
| `extract_claims.py` | `claims` (per answer: a list of claims with `concept`, `state`, `key`, ...) |
| `score.py` | `meaning_classes`, `scores` (`R`, `M`, `T`, `SC`; one value per answer) |
| `judge_answers.py` | `labels` (`correct` / `incorrect` / `not_sure` per answer) |

`evaluate.py` treats each file as one dataset / answer-type combination. It reports
error-detection AUROC, within-question AUROC, question-level Spearman ρ, Brier score and
mean score minus accuracy, per file and averaged over files.

Sampling and extraction can be resumed with `--resume`. To try the scoring and evaluation
steps without any model, run them on a toy file:

```bash
python scripts/score.py --input examples/toy_claims.jsonl --output toy_scores.jsonl
python scripts/evaluate.py toy_scores.jsonl
```

## Settings used in the paper

| Component | Setting |
|---|---|
| VLMs | `google/medgemma-4b-it`, `Qwen/Qwen2.5-VL-7B-Instruct` (Qwen run with `VLM_MAX_PIXELS=1003520`) |
| Sampling | K = 10, temperature 0.7, top-p 0.9, at most 200 new tokens; the system prompt asks for a short rationale and a final `Final answer: ...` sentence ([`clare/models.py`](clare/models.py)) |
| Claim extractor | `Qwen/Qwen2.5-3B-Instruct`, greedy decoding; prompt in [`clare/claims.py`](clare/claims.py) |
| Concept clustering | `sentence-transformers/all-MiniLM-L6-v2`, online clustering, cosine threshold γ = 0.7 |
| SE meaning classes | final answer (MCQ / closed); `microsoft/deberta-large-mnli` bidirectional entailment (open) |
| Labels (evaluation only) | exact match of the final answer (MCQ / closed); `meta-llama/Llama-3.3-70B-Instruct` judge (open) |

## Tests

```bash
pip install -e ".[test]" && python -m pytest tests
```

## Notes

- Concepts are scoped to one question; the clusterer is reset for each question.
- An answer whose extraction fails or yields no claims gets $R = 0.5$.
- The scores rank questions better than they rank answers to the same question
  (within-question AUROC is near chance). Use them to flag questions on which the model
  is unreliable.
- The scores measure agreement among the samples, not whether the image supports the
  answer. A corrupted image, or a misleading hint in the question, can leave them high.
  Pair them with checks of the input.

This is research code, not a medical device.
