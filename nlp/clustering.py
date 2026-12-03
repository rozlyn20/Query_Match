"""Optional advanced feature: topic clustering of questions with K-Means."""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity

from nlp.preprocessing import get_preprocessor
from utils import config


@dataclass
class ClusterInfo:
    cluster_id: int
    size: int
    representative: int          # row index of the question closest to the centroid
    members: list[int]
    keywords: list[str]


def cluster_questions(matrix, texts: list[str], n_clusters: int,
                      seed: int = config.RANDOM_SEED) -> list[ClusterInfo]:
    n = matrix.shape[0]
    if n < 2:
        raise ValueError("Need at least 2 questions to cluster.")
    k = max(2, min(int(n_clusters), n))
    km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(matrix)

    pre = get_preprocessor()
    doc_tokens = [set(pre(t).split()) for t in texts]
    global_df = Counter(tok for toks in doc_tokens for tok in toks)

    clusters = []
    for cid in range(k):
        members = np.flatnonzero(km.labels_ == cid)
        if len(members) == 0:
            continue
        centroid = np.asarray(km.cluster_centers_[cid]).reshape(1, -1)
        sims = cosine_similarity(matrix[members], centroid).ravel()
        rep = int(members[int(np.argmax(sims))])
        local_df = Counter(tok for i in members for tok in doc_tokens[i])
        scored = {t: c * math.log(n / (1 + global_df[t])) for t, c in local_df.items() if len(t) > 1}
        keywords = [t for t, _ in sorted(scored.items(), key=lambda kv: -kv[1])[:5]]
        clusters.append(ClusterInfo(cid, len(members), rep, members.tolist(), keywords))
    return sorted(clusters, key=lambda c: -c.size)
