"""CLARE: CLaim-level Agreement for label-free Reliability Estimation (medical VQA).

Label-free reliability scores for K sampled answers of a vision-language model:
CLARE (R), semantic entropy as a confidence (M), and their average CLARE+SE (T).
See README.md for the pipeline.
"""
from .score import claim_scores, concept_agreement, question_scores, semantic_entropy_scores

__all__ = ["claim_scores", "concept_agreement", "question_scores", "semantic_entropy_scores"]
__version__ = "0.1.0"
