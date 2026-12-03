"""Insights page: model quality (evaluation) and the preprocessing inspector."""
from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from evaluation.model_comparison import (FIGURES, load_results, retrieval_table, run_comparison,
                                         save_results, summary_table)
from nlp.embedding_model import EmbeddingUnavailableError
from services.dataset_loader import DatasetError, load_dataset, load_sample
from ui import components as c
from ui.page_search import md
from ui.state import Workspace, get_embedding_model
from utils import config

STAGES = ["Raw text", "Preprocessing", "Tokenization", "Feature extraction", "Vectorization",
          "Similarity", "Ranked results"]


def _plot(container, fig) -> None:
    container.pyplot(fig)
    plt.close(fig)


def _show_results(results: dict) -> None:
    meta, table = results["meta"], summary_table(results)
    if meta.get("is_sample"):
        st.warning("These numbers come from the tiny bundled sample data. They show that the evaluation works and "
                   "must not be reported as benchmark results.")
    for m, msg in results.get("skipped", {}).items():
        st.error(f"{config.METHODS[m]} was skipped: {msg}")
    best = table.sort_values("F1", ascending=False).iloc[0]
    md(c.stat_tiles([(f"{best['F1']:.2f}", "Best F1 on the test split", best["Method"]),
                     (f"{best['Precision']:.2f}", "Precision", "of flagged pairs that were duplicates"),
                     (f"{best['Recall']:.2f}", "Recall", "of true duplicates that were found"),
                     (f"{table['ms / query'].min():.1f} ms", "Fastest query", f"{meta['n_test']:,} test pairs")]))
    st.caption(f"Source: {meta.get('source') or 'n/a'}. {meta['n_pairs']:,} labelled pairs split "
               f"{meta['n_train']:,} train, {meta['n_val']:,} validation, {meta['n_test']:,} test. "
               "Thresholds are chosen on validation only.")
    st.dataframe(table.round(3), hide_index=True)
    md(c.section_title("Duplicate classification", "Is a pair above the threshold the same as the human label?"))
    a, b = st.columns(2)
    _plot(a, FIGURES["metrics"](results))
    _plot(b, FIGURES["confusion_matrix"](results))
    _plot(st, FIGURES["threshold_selection"](results))
    md(c.section_title("Duplicate retrieval and speed",
                       "Given a question, are its known duplicates ranked first? Precision@K is capped at 1/K when a "
                       "question has one known duplicate, so read it with Recall@K and MRR."))
    a, b = st.columns([2, 1])
    _plot(a, FIGURES["retrieval_at_k"](results))
    _plot(b, FIGURES["latency"](results))
    st.dataframe(retrieval_table(results).round(3), hide_index=True)


def quality_tab(ws: Workspace) -> None:
    st.write("Compares keyword (TF-IDF) and semantic (MiniLM) matching on pairs of questions that humans labelled as "
             "duplicate or not. Every number is computed from those labels. The AskReddit data has no duplicate "
             "labels, so use the sample pairs or upload a labelled file such as Quora Question Pairs.")
    options = ["Bundled sample pairs (demo only)", "Upload labelled pairs"]
    if ws.kind != "sample" and ws.pairs is not None:
        options.insert(0, "Current workspace pairs")
    source = st.radio("Labelled pairs", options, key="cmp_source", horizontal=True)
    pairs, name, is_sample = None, "", False
    if source.startswith("Bundled"):
        res = load_sample()
        pairs, name, is_sample = res.pairs, res.source_name, True
    elif source.startswith("Current"):
        pairs, name = ws.pairs, ws.label
    else:
        up = st.file_uploader("CSV or TSV with question1, question2, is_duplicate (or label)", type=["csv", "tsv", "txt"], key="cmp_upload")
        if up is not None:
            try:
                res = load_dataset(up, max_rows=None, build_corpus=False)
                pairs, name = (res.pairs, up.name) if res.pairs is not None else (None, "")
                if pairs is None:
                    st.error("This file has no labelled pairs.")
            except DatasetError as exc:
                st.error(str(exc))
    if pairs is not None:
        st.write(f"{len(pairs):,} labelled pairs available, {int(pairs.is_duplicate.sum()):,} duplicates.")
        max_pairs = st.number_input("Maximum pairs to evaluate (semantic is slow on a CPU)", 50, max(50, len(pairs)),
                                    min(len(pairs), 5000), step=100, key="cmp_max")
        use_emb = st.checkbox("Include semantic (MiniLM) matching", value=True, key="cmp_emb")
        if st.button("Run evaluation", key="cmp_run", type="primary"):
            subset = pairs.sample(int(max_pairs), random_state=config.RANDOM_SEED) if len(pairs) > max_pairs else pairs
            try:
                with st.status("Running evaluation...", expanded=True) as status:
                    res = run_comparison(subset.reset_index(drop=True), ("tfidf", "embeddings") if use_emb else ("tfidf",),
                                         get_embedding_model(), source=name, is_sample=is_sample, progress=lambda m: st.write(m))
                    status.update(label="Evaluation finished", state="complete")
                st.session_state["comparison"] = res
            except (ValueError, RuntimeError) as exc:
                st.error(str(exc))
    results = st.session_state.get("comparison")
    if results is None and load_results() is not None and st.checkbox("Show results saved by python -m evaluation.evaluate", key="cmp_saved"):
        results = load_results()
    if results:
        _show_results(results)
        if st.button("Save results to the results folder", key="cmp_save"):
            save_results(results, config.RESULTS_DIR)
            st.success(f"Saved to {config.RESULTS_DIR}")


def hood_tab(ws: Workspace) -> None:
    svc = ws.service
    md('<div class="qm-flow">' + "<i>to</i>".join(f"<span>{s}</span>" for s in STAGES) + "</div>")
    text = st.text_input("Question to inspect", key="pipe_text", value="Why isn't my cat purring when I pet it? See https://example.com")
    steps = svc.pre.steps(text)
    st.caption(f"Preprocessing backend: {svc.pre.backend}. Negations and question words are kept on purpose.")
    rows = [("Lowercased", steps["lowercased"]), ("URLs removed", steps["url_removed"]),
            ("Punctuation removed", steps["punctuation_removed"]), ("Tokens", " | ".join(steps["tokens"])),
            ("Stop-words removed", " | ".join(steps["tokens_no_stopwords"])), ("Lemmas (keyword index input)", " | ".join(steps["lemmas"]))]
    st.dataframe(pd.DataFrame(rows, columns=["Stage", "Output"]), hide_index=True)
    a, b = st.columns(2)
    with a:
        st.markdown("**Keyword vector: highest weighted terms**")
        terms = svc.tfidf.explain(text, 10)
        if terms:
            st.dataframe(pd.DataFrame(terms, columns=["Term", "TF-IDF weight"]), hide_index=True)
        else:
            st.info("None of these words are in the index vocabulary.")
    with b:
        st.markdown("**Semantic vector (MiniLM)**")
        if st.checkbox("Compute embedding (loads the model)", key="pipe_emb"):
            try:
                vec = get_embedding_model().encode([text])[0]
                st.write(f"{len(vec)} dimensions. First 10 values:")
                st.bar_chart(pd.Series(vec[:10]))
            except EmbeddingUnavailableError as exc:
                st.error(str(exc))


def insights_page(ws: Workspace) -> None:
    md('<h1 style="margin:6px 0 2px;font:700 2rem var(--f-display)">Insights</h1>'
       '<p class="qm-h2-sub">How well the matching works, and how it works.</p>')
    tab_q, tab_h = st.tabs(["Model quality", "Under the hood"])
    with tab_q:
        quality_tab(ws)
    with tab_h:
        hood_tab(ws)
