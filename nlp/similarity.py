"""Similarity measurement: cosine similarity and top-K ranking."""
from __future__ import annotations

import numpy as np
from scipy import sparse
from sklearn.preprocessing import normalize


def cosine_scores(query_vec, matrix) -> np.ndarray:
    """Cosine similarity between one query vector (1 x d) and all rows of `matrix`.

    `matrix` rows must already be L2-normalised (TF-IDF vectors and our embeddings are), so
    cosine == dot product and the large index is never copied. The query is normalised here.
    """
    q = normalize(query_vec)
    if sparse.issparse(matrix):
        return np.asarray((matrix @ q.T).todense()).ravel() if sparse.issparse(q) else np.asarray(matrix @ q.ravel()).ravel()
    return np.asarray(matrix @ (q.toarray().ravel() if sparse.issparse(q) else q.ravel())).ravel()


def pairwise_cosine(a, b) -> np.ndarray:
    """Row-wise cosine similarity between aligned matrices a[i] <-> b[i]."""
    a, b = normalize(a), normalize(b)
    if sparse.issparse(a):
        return np.asarray(a.multiply(b).sum(axis=1)).ravel()
    return (a * b).sum(axis=1)


def select_top_k(scores: np.ndarray, k: int, mask: np.ndarray | None = None,
                 exclude: set[int] | None = None) -> np.ndarray:
    """Indices of the k highest scores (descending). `mask` keeps only True entries."""
    s = np.asarray(scores, dtype=float).copy()
    if mask is not None:
        s[~np.asarray(mask, dtype=bool)] = -np.inf
    if exclude:
        s[list(exclude)] = -np.inf
    valid = int(np.isfinite(s).sum())
    k = min(int(k), valid)
    if k <= 0:
        return np.array([], dtype=int)
    idx = np.argpartition(-s, k - 1)[:k] if k < len(s) else np.arange(len(s))
    return idx[np.argsort(-s[idx], kind="stable")]
