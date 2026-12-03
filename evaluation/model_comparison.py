"""Run both approaches, build comparison tables and matplotlib figures."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from evaluation.evaluate import (build_retrieval_task, evaluate_classification,
                                 evaluate_retrieval, split_pairs, unique_questions)
from nlp.embedding_model import EmbeddingModel, EmbeddingUnavailableError
from utils import config

COLORS = {"tfidf": "#8790A4", "embeddings": "#4338CA"}
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#C9CFDD",
                     "axes.labelcolor": "#2A3150", "text.color": "#0F1530", "axes.titleweight": "bold",
                     "figure.facecolor": "white", "axes.facecolor": "white", "grid.color": "#EDF0F6"})


def run_comparison(pairs: pd.DataFrame, methods=("tfidf", "embeddings"), embedding_model=None,
                   seed: int = config.RANDOM_SEED, max_queries: int = 500, ks=(1, 3, 5, 10),
                   source: str = "", is_sample: bool = False, progress=None) -> dict:
    say = progress or (lambda msg: None)
    splits = split_pairs(pairs, seed=seed)
    train, val, test = splits
    task = build_retrieval_task(test, max_queries, seed)
    train_texts = unique_questions(train)
    emb = embedding_model or EmbeddingModel()
    results = {"meta": {"source": source, "is_sample": is_sample, "n_pairs": len(pairs), "seed": seed,
                        "n_train": len(train), "n_val": len(val), "n_test": len(test),
                        "ks": list(ks)},
               "models": {}, "skipped": {}}
    for method in methods:
        try:
            if method == "embeddings":
                say("loading sentence-embedding model ...")
                emb.load()
            say(f"{config.METHODS[method]}: duplicate classification ...")
            cls = evaluate_classification(method, splits, emb)
            say(f"{config.METHODS[method]}: duplicate retrieval ...")
            ret = evaluate_retrieval(method, train_texts, task, ks, emb)
            results["models"][method] = {"classification": cls, "retrieval": ret}
        except EmbeddingUnavailableError as exc:
            results["skipped"][method] = str(exc)
    if not results["models"]:
        raise RuntimeError("No model could be evaluated: " + "; ".join(results["skipped"].values()))
    return results


# --------------------------------------------------------------------- tables
def summary_table(results: dict) -> pd.DataFrame:
    rows = []
    for method, r in results["models"].items():
        c, t = r["classification"], r["retrieval"]
        rows.append({
            "Method": config.METHODS[method], "Threshold (val)": c["threshold"],
            "Accuracy": c["accuracy"], "Precision": c["precision"], "Recall": c["recall"], "F1": c["f1"],
            "P@1": t["precision_at_k"].get(1), "P@5": t["precision_at_k"].get(5),
            "Recall@5": t["recall_at_k"].get(5), "Hit@5": t["hit_at_k"].get(5), "MRR": t["mrr"],
            "ms / query": t["ms_per_query"],
        })
    return pd.DataFrame(rows)


def retrieval_table(results: dict) -> pd.DataFrame:
    rows = []
    for method, r in results["models"].items():
        for k in results["meta"]["ks"]:
            t = r["retrieval"]
            rows.append({"Method": config.METHODS[method], "K": k,
                         "Precision@K": t["precision_at_k"][k], "Recall@K": t["recall_at_k"][k],
                         "Hit@K": t["hit_at_k"][k]})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------- figures
def _models(results):
    return list(results["models"])


def fig_metrics(results):
    metrics = ["accuracy", "precision", "recall", "f1"]
    fig, ax = plt.subplots(figsize=(7, 4))
    width = 0.8 / len(_models(results))
    for i, m in enumerate(_models(results)):
        vals = [results["models"][m]["classification"][k] for k in metrics]
        bars = ax.bar(np.arange(4) + i * width, vals, width, label=config.METHODS[m], color=COLORS[m])
        ax.bar_label(bars, fmt="%.2f", fontsize=8)
    ax.set_xticks(np.arange(4) + width * (len(_models(results)) - 1) / 2, [k.capitalize() for k in metrics])
    ax.set_ylim(0, 1.1); ax.set_ylabel("Score (test split)"); ax.set_title("Duplicate classification")
    ax.legend(fontsize=8); fig.tight_layout()
    return fig


def fig_confusion(results):
    ms = _models(results)
    fig, axes = plt.subplots(1, len(ms), figsize=(4.2 * len(ms), 3.8), squeeze=False)
    for ax, m in zip(axes[0], ms):
        cm = np.array(results["models"][m]["classification"]["confusion_matrix"])
        ax.imshow(cm, cmap="Blues")
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, int(v), ha="center", va="center", color="white" if v > cm.max() / 2 else "black")
        ax.set_xticks([0, 1], ["Not dup.", "Duplicate"]); ax.set_yticks([0, 1], ["Not dup.", "Duplicate"])
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(config.METHODS[m].split(" (")[0], fontsize=10)
    fig.tight_layout()
    return fig


def fig_threshold(results):
    fig, ax = plt.subplots(figsize=(7, 4))
    for m in _models(results):
        c = results["models"][m]["classification"]
        curve = pd.DataFrame(c["threshold_curve"])
        ax.plot(curve["threshold"], curve["f1"], color=COLORS[m], label=config.METHODS[m])
        ax.axvline(c["threshold"], color=COLORS[m], ls="--", lw=1)
    ax.set_xlabel("Similarity threshold"); ax.set_ylabel("F1 on VALIDATION split")
    ax.set_title("Threshold selection (dashed = chosen)"); ax.legend(fontsize=8); fig.tight_layout()
    return fig


def fig_retrieval(results):
    ks = results["meta"]["ks"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    for m in _models(results):
        t = results["models"][m]["retrieval"]
        axes[0].plot(ks, [t["precision_at_k"][k] for k in ks], "o-", color=COLORS[m], label=config.METHODS[m])
        axes[1].plot(ks, [t["recall_at_k"][k] for k in ks], "o-", color=COLORS[m], label=config.METHODS[m])
    axes[0].set_title("Precision@K"); axes[1].set_title("Recall@K")
    for ax in axes:
        ax.set_xlabel("K"); ax.set_xticks(ks); ax.set_ylim(0, 1.05)
    axes[0].legend(fontsize=8); fig.tight_layout()
    return fig


def fig_latency(results):
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ms = _models(results)
    vals = [results["models"][m]["retrieval"]["ms_per_query"] for m in ms]
    bars = ax.bar([config.METHODS[m].split(" (")[0] for m in ms], vals, color=[COLORS[m] for m in ms])
    ax.bar_label(bars, fmt="%.2f ms", fontsize=8); ax.set_ylabel("Mean ms per query")
    ax.set_title("Query response time"); fig.tight_layout()
    return fig


FIGURES = {"metrics": fig_metrics, "confusion_matrix": fig_confusion, "threshold_selection": fig_threshold,
           "retrieval_at_k": fig_retrieval, "latency": fig_latency}


def save_results(results: dict, outdir) -> None:
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "comparison_results.json").write_text(json.dumps(results, indent=2, default=float), encoding="utf-8")
    summary_table(results).to_csv(out / "comparison_summary.csv", index=False)
    retrieval_table(results).to_csv(out / "retrieval_at_k.csv", index=False)
    for name, fn in FIGURES.items():
        fig = fn(results)
        fig.savefig(out / f"{name}.png", dpi=150)
        plt.close(fig)


def load_results(path=None) -> dict | None:
    path = Path(path or config.RESULTS_DIR / "comparison_results.json")
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    for r in data.get("models", {}).values():           # JSON turns int keys into strings
        for key in ("precision_at_k", "recall_at_k", "hit_at_k"):
            r["retrieval"][key] = {int(k): v for k, v in r["retrieval"][key].items()}
    return data
