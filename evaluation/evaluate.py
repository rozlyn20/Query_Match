"""Evaluation of the two approaches on LABELLED data.

Two separate evaluations (do not mix them up):

1. Duplicate CLASSIFICATION  -- for each labelled pair, is cosine similarity >= threshold
   the same as the human label?  Threshold is chosen on the VALIDATION split only;
   the reported numbers come from the untouched TEST split.
2. Duplicate RETRIEVAL       -- given a question, are its known duplicates ranked near the
   top of a corpus?  Metrics: Precision@K, Recall@K, Hit@K, MRR, query latency.
   This is a proxy for answer recommendation (a duplicate's answer is a relevant answer);
   judging whether an answer itself is correct would need answer-level relevance labels.

Command line:
    python -m evaluation.evaluate --pairs data/quora_train.csv --max-pairs 20000
    python -m evaluation.evaluate --sample          # tiny bundled demo (not a real benchmark)
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from evaluation.metrics import (best_threshold, classification_metrics, confusion_matrix,
                                hit_at_k, precision_at_k, recall_at_k, reciprocal_rank)
from nlp.embedding_model import EmbeddingModel
from nlp.similarity import cosine_scores, pairwise_cosine
from nlp.tfidf_model import TfidfModel
from utils import config


def make_model(method: str, embedding_model: EmbeddingModel | None = None):
    if method == "tfidf":
        return TfidfModel()
    if method == "embeddings":
        return embedding_model or EmbeddingModel()
    raise ValueError(f"Unknown method {method}")


def split_pairs(pairs: pd.DataFrame, val_frac=0.15, test_frac=0.15, seed=config.RANDOM_SEED):
    """Stratified train / validation / test split of labelled pairs."""
    if len(pairs) < 20:
        raise ValueError("At least 20 labelled pairs are needed for a train/validation/test split.")
    y = pairs["is_duplicate"]
    if y.value_counts().min() < 4:
        raise ValueError("Each class (duplicate / not duplicate) needs at least 4 pairs.")
    rest, test = train_test_split(pairs, test_size=test_frac, stratify=y, random_state=seed)
    train, val = train_test_split(rest, test_size=val_frac / (1 - test_frac),
                                  stratify=rest["is_duplicate"], random_state=seed)
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def unique_questions(*frames: pd.DataFrame) -> list[str]:
    seen, out = set(), []
    for f in frames:
        for text in pd.concat([f["question1"], f["question2"]]):
            k = text.strip().lower()
            if k not in seen:
                seen.add(k)
                out.append(text)
    return out


def score_pairs(model, pairs: pd.DataFrame) -> np.ndarray:
    return pairwise_cosine(model.encode(pairs["question1"].tolist()),
                           model.encode(pairs["question2"].tolist()))


# ------------------------------------------------------------ 1. classification
def evaluate_classification(method: str, splits, embedding_model=None) -> dict:
    train, val, test = splits
    model = make_model(method, embedding_model)
    model.fit(unique_questions(train))                       # TF-IDF vocabulary from TRAIN only
    s_val = score_pairs(model, val)
    threshold, val_f1, curve = best_threshold(val["is_duplicate"], s_val)   # validation only
    t0 = perf_counter()
    s_test = score_pairs(model, test)
    ms_per_pair = (perf_counter() - t0) * 1000 / max(len(test), 1)
    pred = s_test >= threshold
    m = classification_metrics(test["is_duplicate"], pred)
    y = test["is_duplicate"].to_numpy()
    return {
        "method": method, "threshold": threshold, "val_f1": val_f1,
        "n_train": len(train), "n_val": len(val), "n_test": len(test),
        **m, "confusion_matrix": confusion_matrix(y, pred).tolist(),
        "threshold_curve": curve.to_dict("records"), "ms_per_pair": ms_per_pair,
        "mean_score_duplicates": float(s_test[y == 1].mean()) if (y == 1).any() else None,
        "mean_score_non_duplicates": float(s_test[y == 0].mean()) if (y == 0).any() else None,
    }


# ------------------------------------------------------------ 2. retrieval
def build_retrieval_task(test_pairs: pd.DataFrame, max_queries: int, seed: int):
    texts, index = [], {}
    for text in pd.concat([test_pairs["question1"], test_pairs["question2"]]):
        k = text.strip().lower()
        if k not in index:
            index[k] = len(texts)
            texts.append(text)
    relevant = defaultdict(set)
    for a, b, label in test_pairs[["question1", "question2", "is_duplicate"]].itertuples(index=False):
        if label == 1:
            i, j = index[a.strip().lower()], index[b.strip().lower()]
            if i != j:
                relevant[i].add(j)
                relevant[j].add(i)
    queries = sorted(relevant)
    if len(queries) > max_queries:
        queries = sorted(np.random.default_rng(seed).choice(queries, max_queries, replace=False).tolist())
    return texts, relevant, queries


def evaluate_retrieval(method: str, train_texts, task, ks=(1, 3, 5, 10), embedding_model=None) -> dict:
    texts, relevant, queries = task
    if not queries:
        raise ValueError("The test split contains no duplicate pairs, retrieval cannot be evaluated.")
    model = make_model(method, embedding_model)
    model.fit(train_texts)
    corpus = model.encode(texts)
    per_k = {k: {"p": [], "r": [], "h": []} for k in ks}
    rr, times = [], []
    for q in queries:
        t0 = perf_counter()
        scores = cosine_scores(model.encode([texts[q]]), corpus)
        scores[q] = -np.inf                                   # a question is not its own duplicate
        order = np.argsort(-scores, kind="stable")
        ranked = order[order != q].tolist()
        times.append((perf_counter() - t0) * 1000)
        rel = relevant[q]
        rr.append(reciprocal_rank(ranked, rel))
        for k in ks:
            per_k[k]["p"].append(precision_at_k(ranked, rel, k))
            per_k[k]["r"].append(recall_at_k(ranked, rel, k))
            per_k[k]["h"].append(hit_at_k(ranked, rel, k))
    return {
        "method": method, "n_queries": len(queries), "corpus_size": len(texts),
        "precision_at_k": {k: float(np.mean(v["p"])) for k, v in per_k.items()},
        "recall_at_k": {k: float(np.mean(v["r"])) for k, v in per_k.items()},
        "hit_at_k": {k: float(np.mean(v["h"])) for k, v in per_k.items()},
        "mrr": float(np.mean(rr)), "ms_per_query": float(np.mean(times)),
    }


# ------------------------------------------------------------ CLI
def main(argv=None) -> None:
    from evaluation.model_comparison import run_comparison, save_results, summary_table
    from services.dataset_loader import load_dataset, load_sample

    ap = argparse.ArgumentParser(description="Evaluate TF-IDF vs sentence embeddings on labelled pairs.")
    ap.add_argument("--pairs", help="CSV/TSV with question1, question2, is_duplicate (e.g. Quora Question Pairs)")
    ap.add_argument("--sample", action="store_true", help="use the bundled SAMPLE data (demo only)")
    ap.add_argument("--max-pairs", type=int, default=20000, help="random subset size (embeddings are slow on CPU)")
    ap.add_argument("--max-queries", type=int, default=500)
    ap.add_argument("--methods", nargs="+", default=["tfidf", "embeddings"], choices=list(config.METHODS))
    ap.add_argument("--output", default=str(config.RESULTS_DIR))
    ap.add_argument("--seed", type=int, default=config.RANDOM_SEED)
    args = ap.parse_args(argv)

    if args.sample:
        res = load_sample()
    elif args.pairs:
        res = load_dataset(args.pairs, max_rows=None, build_corpus=False)
    else:
        ap.error("provide --pairs FILE or --sample")
    if res.pairs is None:
        ap.error("this file has no labelled pairs (needs question1, question2, is_duplicate)")
    pairs = res.pairs
    if len(pairs) > args.max_pairs:
        pairs = pairs.sample(args.max_pairs, random_state=args.seed).reset_index(drop=True)
    print(f"Evaluating on {len(pairs):,} labelled pairs ({res.source_name}) ...")
    results = run_comparison(pairs, args.methods, seed=args.seed, max_queries=args.max_queries,
                             source=res.source_name, is_sample=res.is_sample,
                             progress=lambda msg: print("  -", msg))
    save_results(results, args.output)
    print(summary_table(results).round(3).to_string(index=False))
    for m, msg in results["skipped"].items():
        print(f"[skipped {m}] {msg}")
    print(f"Saved results and charts to {args.output}")


if __name__ == "__main__":
    main()
