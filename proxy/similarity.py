"""
Hand-rolled TF-IDF + cosine similarity (math, collections, re only).

The "corpus" for IDF purposes is recomputed on every comparison from the
currently active (non-expired) cache entries for a single API key, plus the
incoming query. This keeps the implementation self-contained (no external
corpus needed) and keeps semantics per-key, matching the requirement that
dedup only compares requests "from the same API key."
"""
import math
import re
from collections import Counter
from typing import Dict, List

_WORD_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> List[str]:
    return _WORD_RE.findall(text.lower())


def compute_tfidf_vectors(documents: List[List[str]]) -> List[Dict[str, float]]:
    """documents: list of token lists. Returns one TF-IDF weight dict per
    document, in the same order."""
    n_docs = len(documents)
    doc_freq: Counter = Counter()
    for doc in documents:
        for term in set(doc):
            doc_freq[term] += 1

    # Smoothed IDF (add-one smoothing) avoids division-by-zero / negative
    # weights when a term appears in every document, or when there's only
    # a single document in the corpus.
    idf = {
        term: math.log((n_docs + 1) / (df + 1)) + 1.0
        for term, df in doc_freq.items()
    }

    vectors = []
    for doc in documents:
        length = len(doc) or 1
        tf = Counter(doc)
        vec = {term: (count / length) * idf[term] for term, count in tf.items()}
        vectors.append(vec)
    return vectors


def cosine_similarity(vec_a: Dict[str, float], vec_b: Dict[str, float]) -> float:
    if not vec_a or not vec_b:
        return 0.0
    common_terms = set(vec_a) & set(vec_b)
    dot = sum(vec_a[t] * vec_b[t] for t in common_terms)
    norm_a = math.sqrt(sum(v * v for v in vec_a.values()))
    norm_b = math.sqrt(sum(v * v for v in vec_b.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)
