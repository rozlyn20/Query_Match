"""Topic discovery for the Explore page.

TF-IDF -> LSA (truncated SVD) -> MiniBatch K-Means. A question is only given a topic when it is
reasonably close to its cluster centre; the rest stay topic-less (-1) instead of forming a junk cluster.
"""
from __future__ import annotations

import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from nlp.preprocessing import PRESERVED, get_preprocessor
from utils import config

GENERIC = {"people", "one", "get", "would", "thing", "ever", "something", "like", "good", "make", "go",
           "want", "know", "think", "say", "reddit", "redditors", "redditor", "favorite", "best", "first",
           "time", "year", "life", "day", "story", "etc", "actually", "really", "still", "much", "got",
           "seem", "ama", "use", "someone", "anyone", "everyone"}


def compute_topics(texts: list[str], n_topics: int = 36, min_similarity: float = 0.5, min_size: int = 50,
                   seed: int = config.RANDOM_SEED):
    """Return (assignment per text with -1 = no topic, {topic_id: label}) with contiguous topic ids."""
    pre = get_preprocessor()
    processed = [" ".join(t for t in pre(x).split() if not t.isdigit()) for x in texts]
    vec = TfidfVectorizer(tokenizer=str.split, lowercase=False, token_pattern=None, sublinear_tf=True,
                          min_df=8, max_df=0.03, max_features=30000, stop_words=sorted(GENERIC | PRESERVED))
    X = normalize(vec.fit_transform(processed))
    Z = normalize(TruncatedSVD(min(100, X.shape[1] - 1), random_state=seed).fit_transform(X))
    km = MiniBatchKMeans(n_clusters=n_topics, random_state=seed, n_init=3, batch_size=8192, max_iter=80).fit(Z)
    centers = normalize(km.cluster_centers_)
    sim = (Z * centers[km.labels_]).sum(axis=1)
    has_signal = np.asarray(X.sum(axis=1)).ravel() > 0
    raw = np.where((sim >= min_similarity) & has_signal, km.labels_, -1)

    terms = np.array(vec.get_feature_names_out())
    assignment = np.full(len(texts), -1, dtype=int)
    labels: dict[int, str] = {}
    for c in np.argsort(-np.bincount(raw[raw >= 0], minlength=n_topics)):
        members = np.flatnonzero(raw == c)
        if len(members) < min_size:
            continue
        top = terms[np.argsort(-np.asarray(X[members].mean(axis=0)).ravel())[:3]]
        new_id = len(labels)
        labels[new_id] = ", ".join(top)
        assignment[members] = new_id
    return assignment, labels
