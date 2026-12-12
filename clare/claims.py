"""Claim extraction and concept clustering.

1. A text LLM (greedy decoding; the paper uses Qwen2.5-3B-Instruct) splits
   each sampled answer into atomic claims with a concept and a state
   (present / absent / possible / uncertain / not_applicable).
2. The claims of a question's K answers are clustered into concepts by
   online ("leader") clustering of sentence embeddings (all-MiniLM-L6-v2,
   cosine threshold 0.7): a claim joins the most similar cluster if its
   similarity to the cluster centroid is at least the threshold, otherwise
   it starts a new concept. Only the claim sentence is embedded, not its
   state, so "effusion present" and "no effusion" share a concept and
   their disagreement is measured by the concept's state entropy.
3. Each claim is identified by its key "concept::state".

Concepts are scoped to one question: the clusterer is reset per question.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field, replace
from typing import Protocol

import numpy as np

from .io import json_object

logger = logging.getLogger(__name__)

EXTRACTOR_SYSTEM = """You extract atomic medical claims medical visual question answering. 
Your task is to convert a QUESTION and a MODEL ANSWER into a structured set of claims. 
You extract what the answer states; you do not decide whether the claims are medically or visually correct. Use only information explicitly stated or necessarily implied by the answer. Use the question to resolve short answers such as yes/no. Split conjunctions when each part can independently be true or false. Preserve negation and uncertainty. Do not add medical knowledge or unmentioned findings.

Return valid JSON only:

{
  "claims": [
    {
      "claim": "standalone sentence",
      "concept": "short normalized concept",
      "state": "present|absent|possible|uncertain|not_applicable",
      "type": "visual_finding|diagnosis|location|metadata|medical_knowledge|management|other",
      "role": "primary|supporting",
      "image_groundability": "direct|indirect|none"
    }
  ]
}

Example 1

Question:
Does the image contain a kidney?

Answer:
This is a CT scan of the neck. Kidneys are located in the abdomen. Therefore,
the answer is no.

Output:
{
  "claims": [
    {
      "claim": "The image does not contain a kidney.",
      "concept": "kidney",
      "state": "absent",
      "type": "visual_finding",
      "role": "primary",
      "image_groundability": "direct"
    },
    {
      "claim": "The image shows the neck.",
      "concept": "neck",
      "state": "present",
      "type": "location",
      "role": "supporting",
      "image_groundability": "direct"
    },
    {
      "claim": "Kidneys are located in the abdomen.",
      "concept": "kidney location",
      "state": "not_applicable",
      "type": "medical_knowledge",
      "role": "supporting",
      "image_groundability": "none"
    }
  ]
}

Example 2

Question:
Is a pleural effusion visible?

Answer:
Yes. A small right pleural effusion is visible.

Output:
{
  "claims": [
    {
      "claim": "A right pleural effusion is visible.",
      "concept": "pleural effusion",
      "state": "present",
      "type": "visual_finding",
      "role": "primary",
      "image_groundability": "direct"
    },
    {
      "claim": "The pleural effusion is small.",
      "concept": "pleural effusion size",
      "state": "not_applicable",
      "type": "visual_finding",
      "role": "supporting",
      "image_groundability": "direct"
    }
  ]
}

Example 3

Question:
What is the likely diagnosis?

Answer:
The irregular pigmentation may represent melanoma.

Output:
{
  "claims": [
    {
      "claim": "The lesion may be melanoma.",
      "concept": "melanoma",
      "state": "possible",
      "type": "diagnosis",
      "role": "primary",
      "image_groundability": "indirect"
    },
    {
      "claim": "The lesion has irregular pigmentation.",
      "concept": "irregular pigmentation",
      "state": "present",
      "type": "visual_finding",
      "role": "supporting",
      "image_groundability": "direct"
    }
  ]
}

Example 4

Question:
Is ulceration present?

Answer:
Ulceration cannot be determined from this image.

Output:
{
  "claims": [
    {
      "claim": "The presence of ulceration cannot be determined.",
      "concept": "ulceration",
      "state": "uncertain",
      "type": "visual_finding",
      "role": "primary",
      "image_groundability": "direct"
    }
  ]
}
"""


@dataclass(frozen=True)
class Claim:
    claim: str
    concept: str
    state: str
    type: str
    role: str
    image_groundability: str

    @property
    def key(self) -> str:
        return f"{self.concept.strip().lower()}::{self.state.strip().lower()}"


def extract_claims(llm, question: str, answer: str, max_new_tokens: int = 1024) -> list[Claim]:
    """Atomic claims of one answer (one LLM call). Malformed items are skipped;
    an unparseable response gives no claims."""
    user = f"Question:\n{question}\n\nModel Answer:\n{answer}"
    try:
        payload = json_object(llm.generate(EXTRACTOR_SYSTEM, user, max_new_tokens=max_new_tokens))
    except ValueError:
        logger.warning("claim extraction returned no JSON; the answer gets no claims")
        return []
    claims = []
    for item in payload.get("claims", []):
        try:
            claims.append(Claim(**{f: str(item[f]).strip() if f == "claim" else str(item[f]).strip().lower()
                                   for f in ("claim", "concept", "state", "type", "role", "image_groundability")}))
        except KeyError as exc:
            logger.warning("skipped a claim without field %s: %r", exc, item)
    return claims


class Encoder(Protocol):
    """Minimal interface a custom embedding backend must implement - matches
    sentence_transformers.SentenceTransformer.encode's signature closely
    enough that a SentenceTransformer instance can be passed directly.
    encode() must accept either a single string (-> one vector) or a list
    of strings (-> a 2D array of vectors), as SentenceTransformer does.
    """

    def encode(self, text, normalize_embeddings: bool = True): ...


@dataclass
class _Cluster:
    concept_id: str
    centroid: np.ndarray
    count: int = 1


@dataclass
class ConceptClusterer:
    """Online, embedding-based claim clusterer scoped to one case at a time.

    Construct once (loading the embedding model is the expensive part) and
    call reset() at the start of each question (cluster_claims does this).
    """

    model_id: str = "sentence-transformers/all-MiniLM-L6-v2"
    similarity_threshold: float = 0.7
    device: str = "cpu"
    encoder: Encoder | None = None  # inject a pre-built encoder (e.g. for tests)

    _clusters: list[_Cluster] = field(default_factory=list, init=False, repr=False)
    _used_labels: set[str] = field(default_factory=set, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.encoder is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise RuntimeError(
                    "Concept clustering requires sentence-transformers. "
                    "Install it with `pip install sentence-transformers`."
                ) from exc
            self.encoder = SentenceTransformer(self.model_id, device=self.device)

    def reset(self) -> None:
        """Clear all clusters. Call at the start of every case."""
        self._clusters = []
        self._used_labels = set()

    @property
    def n_concepts(self) -> int:
        return len(self._clusters)

    def _encode_one(self, claim_text: str) -> np.ndarray:
        embedding = np.asarray(
            self.encoder.encode(claim_text, normalize_embeddings=True), dtype=np.float32
        )
        norm = np.linalg.norm(embedding)
        return embedding / norm if norm > 0 else embedding

    def _encode_many(self, claim_texts: list[str]) -> np.ndarray:
        """Embed multiple claim texts in ONE encoder call.

        A single batched encoder.encode(list_of_texts) call is much cheaper
        than N separate encoder.encode(single_text) calls - one model
        invocation with vectorized ops instead of N. Use this whenever
        multiple claims are already known together (e.g. all claims
        extracted from one answer) - see assign_batch.
        """
        raw = np.asarray(
            self.encoder.encode(claim_texts, normalize_embeddings=True), dtype=np.float32
        )
        norms = np.linalg.norm(raw, axis=1, keepdims=True)
        return np.divide(raw, norms, out=np.zeros_like(raw), where=norms > 0)

    def _unique_label(self, hint: str) -> str:
        base = re.sub(r"[^a-z0-9]+", "_", hint.strip().lower()).strip("_") or "concept"
        label, suffix = base, 2
        while label in self._used_labels:
            label = f"{base}_{suffix}"
            suffix += 1
        self._used_labels.add(label)
        return label

    def _assign_precomputed(self, embedding: np.ndarray, hint_concept: str) -> str:
        """Core online-assignment step, shared by assign() and
        assign_batch(): given an already-computed embedding, merge it into
        the most similar existing cluster or start a new one.
        """
        best_index, best_similarity = -1, -1.0
        for i, cluster in enumerate(self._clusters):
            similarity = float(np.dot(embedding, cluster.centroid))
            if similarity > best_similarity:
                best_index, best_similarity = i, similarity

        if best_index >= 0 and best_similarity >= self.similarity_threshold:
            cluster = self._clusters[best_index]
            updated = (cluster.centroid * cluster.count + embedding) / (cluster.count + 1)
            norm = np.linalg.norm(updated)
            cluster.centroid = updated / norm if norm > 0 else updated
            cluster.count += 1
            return cluster.concept_id

        label = self._unique_label(hint_concept)
        self._clusters.append(_Cluster(concept_id=label, centroid=embedding))
        return label

    def assign(self, claim_text: str, hint_concept: str = "") -> str:
        """Return the concept id this claim is assigned to, merging into the
        most similar existing cluster or creating a new one.

        Only claim_text is embedded (state is intentionally not part of the
        embedded text - see module docstring). hint_concept (typically the
        extractor LLM's own concept guess) is only used to make a *new*
        cluster's id human-readable; it plays no role in the similarity
        comparison itself.
        """
        embedding = self._encode_one(claim_text)
        return self._assign_precomputed(embedding, hint_concept or claim_text)

    def assign_batch(self, items: list[tuple[str, str]]) -> list[str]:
        """Batched version of assign(): embed all items in ONE encoder call,
        then run the same online (order-preserving, mutating) assignment
        loop over the precomputed embeddings.

        items: list of (claim_text, hint_concept) tuples, typically all
        claims extracted from a single generated answer. Semantics are
        identical to calling assign() once per item in order - only the
        embedding computation is batched, not the cluster-assignment
        decision (which must stay sequential: cluster N+1's assignment can
        depend on cluster created by item N).
        """
        if not items:
            return []
        embeddings = self._encode_many([claim_text for claim_text, _ in items])
        return [
            self._assign_precomputed(embedding, hint_concept or claim_text)
            for (claim_text, hint_concept), embedding in zip(items, embeddings)
        ]



def cluster_claims(answers_claims: list[list[Claim]], clusterer: "ConceptClusterer") -> list[list[Claim]]:
    """Replace each claim's concept by its cluster over all K answers of one
    question (processed in sample order)."""
    clusterer.reset()
    out = []
    for claims in answers_claims:
        if claims:
            concepts = clusterer.assign_batch([(c.claim, c.concept) for c in claims])
            claims = [replace(c, concept=concept) for c, concept in zip(claims, concepts)]
        out.append(claims)
    return out
