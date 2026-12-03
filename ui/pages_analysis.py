"""NLP Pipeline, Model Comparison and Topic Clustering pages."""
from __future__ import annotations

import html

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from evaluation.model_comparison import (FIGURES, load_results, retrieval_table, run_comparison,
                                         save_results, summary_table)
from nlp.clustering import cluster_questions
from nlp.embedding_model import EmbeddingUnavailableError
from services.dataset_loader import DatasetError, load_dataset
from ui.common import get_embedding_model, md_escape, notes
from utils import config

STAGES = [
    ("Raw Text", "The question exactly as typed (HTML tags are stripped if present)."),
    ("Preprocessing", "Lowercase, remove URLs, expand contractions (don't → do not), remove punctuation."),
    ("Tokenization", "Split the cleaned text into word tokens."),
    ("Feature Extraction", "TF-IDF: stop-words removed (negations and question words kept) and words "
                           "lemmatized. Embeddings: lightly cleaned text goes straight to the neural model."),
    ("Vectorization", "TF-IDF: sparse vector of unigram + bigram weights. MiniLM: dense 384-dimensional vector."),
    ("Similarity Calculation", "Cosine similarity between the query vector and every indexed question vector."),
    ("Ranked Results", "Sort by similarity, apply the duplicate threshold, return the top-K questions and answers."),
]


def pipeline() -> None:
    st.header("NLP Pipeline")
    flow = '<span class="qm-arrow">→</span>'.join(f'<div class="qm-stage">{html.escape(n)}</div>' for n, _ in STAGES)
    st.markdown(f'<div class="qm-pipeline">{flow}</div>', unsafe_allow_html=True)
    st.table(pd.DataFrame(STAGES, columns=["Stage", "What happens"]).set_index("Stage"))

    service = st.session_state["service"]
    st.subheader("Inspect the preprocessing of a question")
    text = st.text_input("Example question", key="pipe_text",
                         value="Why isn't my React component re-rendering? See https://react.dev/learn")
    steps = service.pre.steps(text)
    st.caption(f"Preprocessing backend: {service.pre.backend}")
    rows = [("1. Raw text", steps["raw"]), ("2. Lowercased", steps["lowercased"]),
            ("3. URLs removed", steps["url_removed"]), ("4. Punctuation removed", steps["punctuation_removed"]),
            ("5. Tokens", " | ".join(steps["tokens"])),
            ("6. Stop-words removed (negations / question words kept)", " | ".join(steps["tokens_no_stopwords"])),
            ("   removed words", " | ".join(steps["removed_stopwords"])),
            ("7. Lemmas (final TF-IDF input)", " | ".join(steps["lemmas"]))]
    st.dataframe(pd.DataFrame(rows, columns=["Stage", "Output"]), hide_index=True)

    st.subheader("Vectorization")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**TF-IDF: highest-weighted terms**")
        terms = service.tfidf.explain(text, 10)
        if terms:
            st.dataframe(pd.DataFrame(terms, columns=["Term", "TF-IDF weight"]), hide_index=True)
        else:
            st.info("No known vocabulary terms in this text.")
    with col2:
        st.markdown("**Sentence embedding (MiniLM)**")
        if st.checkbox("Compute embedding (loads the model)", key="pipe_emb"):
            try:
                with st.spinner("Encoding..."):
                    vec = get_embedding_model().encode([text])[0]
                st.write(f"Dense vector with {len(vec)} dimensions. First 10 values:")
                st.bar_chart(pd.Series(vec[:10]))
            except EmbeddingUnavailableError as exc:
                st.error(str(exc))

    st.subheader("Similarity calculation and ranked results")
    try:
        out = service.search(text, st.session_state["method"], 5)
        notes(out.note, out.method_used, out.elapsed_ms)
        st.dataframe(pd.DataFrame({"Rank": [r.rank for r in out.results],
                                   "Similarity %": [r.percent for r in out.results],
                                   "Question": [r.title for r in out.results]}), hide_index=True)
    except ValueError as exc:
        st.error(str(exc))


def _plot(container, fig) -> None:
    container.pyplot(fig)
    plt.close(fig)


def _show_results(results: dict) -> None:
    meta = results["meta"]
    if meta.get("is_sample"):
        st.warning("These numbers come from the tiny bundled SAMPLE data. They only demonstrate that the "
                   "evaluation code works and must not be reported as benchmark results.")
    st.caption(f"Source: {meta.get('source') or 'n/a'} · {meta['n_pairs']:,} labelled pairs · "
               f"train/val/test = {meta['n_train']:,}/{meta['n_val']:,}/{meta['n_test']:,} · seed {meta['seed']}")
    for m, msg in results.get("skipped", {}).items():
        st.error(f"{config.METHODS[m]} was skipped: {msg}")
    st.markdown("#### Summary")
    st.dataframe(summary_table(results).round(3), hide_index=True)
    st.markdown("#### 1. Duplicate classification (threshold chosen on validation, scores on test)")
    c1, c2 = st.columns(2)
    _plot(c1, FIGURES["metrics"](results))
    _plot(c2, FIGURES["confusion_matrix"](results))
    _plot(st, FIGURES["threshold_selection"](results))
    st.markdown("#### 2. Duplicate retrieval (ranking) and speed")
    st.caption("A query is a question with at least one known duplicate in the test split; the corpus is every "
               "test question. With only ~1 relevant item per query, Precision@K is capped at 1/K, so read it "
               "together with Recall@K, Hit@K and MRR. Retrieval is a proxy for answer recommendation; answer "
               "correctness itself is not measured because that needs answer-level relevance labels.")
    c3, c4 = st.columns([2, 1])
    _plot(c3, FIGURES["retrieval_at_k"](results))
    _plot(c4, FIGURES["latency"](results))
    st.dataframe(retrieval_table(results).round(3), hide_index=True)


def comparison() -> None:
    st.header("Model Comparison")
    st.write("Compares **TF-IDF + cosine** with **sentence embeddings + cosine** on labelled question pairs. "
             "Nothing here is hard-coded: every number is computed from the dataset labels.")
    lr = st.session_state["load_result"]
    options = []
    if lr.pairs is not None:
        options.append("Current dataset" + (" (SAMPLE DATA)" if lr.is_sample else ""))
    options.append("Upload a labelled pairs file (e.g. Quora Question Pairs)")
    source = st.radio("Labelled pairs source", options, key="cmp_source")
    pairs, name, is_sample = None, "", False
    if source.startswith("Current"):
        pairs, name, is_sample = lr.pairs, lr.source_name, lr.is_sample
    else:
        up = st.file_uploader("CSV/TSV with question1, question2, is_duplicate (or label)", type=["csv", "tsv", "txt"],
                              key="cmp_upload")
        if up is not None:
            try:
                res = load_dataset(up, max_rows=None, build_corpus=False)
                if res.pairs is None:
                    st.error("This file has no labelled pairs.")
                else:
                    pairs, name = res.pairs, up.name
            except DatasetError as exc:
                st.error(str(exc))
    if pairs is not None:
        st.write(f"{len(pairs):,} labelled pairs available ({int(pairs.is_duplicate.sum()):,} duplicates).")
        max_pairs = st.number_input("Maximum pairs to evaluate (embeddings are slow on a CPU)", 50,
                                    max(50, len(pairs)), min(len(pairs), 5000), step=100, key="cmp_max")
        use_emb = st.checkbox("Include sentence embeddings", value=True, key="cmp_emb")
        if st.button("Run evaluation", key="cmp_run"):
            subset = pairs.sample(int(max_pairs), random_state=config.RANDOM_SEED) if len(pairs) > max_pairs else pairs
            methods = ("tfidf", "embeddings") if use_emb else ("tfidf",)
            try:
                with st.status("Running evaluation...", expanded=True) as status:
                    res = run_comparison(subset.reset_index(drop=True), methods, get_embedding_model(),
                                         source=name, is_sample=is_sample, progress=lambda m: st.write(m))
                    status.update(label="Evaluation finished", state="complete")
                st.session_state["comparison"] = res
            except (ValueError, RuntimeError) as exc:
                st.error(str(exc))
    results = st.session_state.get("comparison")
    if results is None:
        saved = load_results()
        if saved is not None and st.checkbox("Show last results saved by `python -m evaluation.evaluate`", key="cmp_saved"):
            results = saved
    if results:
        _show_results(results)
        if st.button("Save these results to the results/ folder", key="cmp_save"):
            save_results(results, config.RESULTS_DIR)
            st.success(f"Saved to {config.RESULTS_DIR}")


def clustering() -> None:
    st.header("Topic Clusters (optional)")
    st.write("Groups similar questions with K-Means on the active representation and shows the question "
             "closest to each cluster centre.")
    service = st.session_state["service"]
    n = len(service.texts)
    if n < 4:
        st.info("Need at least 4 questions to cluster.")
        return
    k = st.slider("Number of clusters", 2, min(30, n), min(8, max(2, n // 4)), key="cl_k")
    if st.button("Cluster questions", key="cl_run"):
        try:
            with st.spinner("Clustering..."):
                matrix, used, note = service.get_matrix(st.session_state["method"])
                clusters = cluster_questions(matrix, service.texts, k)
            notes(note, used, 0.0)
            st.session_state["clusters"] = clusters
        except ValueError as exc:
            st.error(str(exc))
    for c in st.session_state.get("clusters", []):
        if c.representative >= n:
            continue
        with st.expander(f"Cluster {c.cluster_id + 1} · {c.size} questions · {', '.join(c.keywords) or '-'}"):
            st.markdown(f"**Representative question:** {md_escape(service.df.loc[c.representative, 'question_title'])}")
            st.dataframe(service.df.loc[c.members, ["question_id", "question_title"]], hide_index=True)
