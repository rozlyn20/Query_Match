"""Home, Similar Question Search and Duplicate Detection pages."""
from __future__ import annotations

import streamlit as st

from services.search_service import DUPLICATE_DISCLAIMER
from ui.common import notes, render_result, sample_banner
from utils import config


def search_block(prefix: str, show_k: bool = True) -> None:
    """Query form + results (similar questions tab and recommended answers tab)."""
    method = st.session_state["method"]
    service, recommender = st.session_state["service"], st.session_state["recommender"]
    with st.form(f"{prefix}_form"):
        query = st.text_input("Ask a question", key=f"{prefix}_query",
                              placeholder="e.g. Why does React render my component multiple times?")
        top_k = st.slider("Number of results", 1, 10, config.DEFAULT_TOP_K, key=f"{prefix}_k") if show_k \
            else config.DEFAULT_TOP_K
        submitted = st.form_submit_button("Search")
    state_key = f"last_query_{prefix}"
    if submitted:
        if not query.strip():
            st.session_state.pop(state_key, None)
            st.warning("Please enter a question first.")
            return
        st.session_state[state_key] = query
    query = st.session_state.get(state_key)
    if not query:
        return
    try:
        with st.spinner("Searching (the first sentence-embedding search builds the index and can take a while)..."):
            found = service.search(query, method, top_k)
            rec = recommender.recommend(query, method, top_k)
    except ValueError as exc:
        st.error(str(exc))
        return
    tab_sim, tab_ans = st.tabs(["Similar questions", "Recommended answers"])
    with tab_sim:
        notes(found.note, found.method_used, found.elapsed_ms)
        if not found.results:
            st.info("No similar questions found.")
        for r in found.results:
            render_result(r, show_answer=True)
    with tab_ans:
        st.caption("Only questions that actually have an answer are listed here.")
        if rec.message:
            st.info(rec.message)
        for r in rec.output.results:
            render_result(r, show_answer=True)


def home() -> None:
    st.markdown('<div class="qm-hero"><h1>🔎 QueryMatch</h1>'
                '<p>Semantic question matching and answer recommendation: find questions that mean the '
                'same thing, spot potential duplicates and reuse answers that already exist.</p></div>',
                unsafe_allow_html=True)
    sample_banner()
    stats = st.session_state["service"].stats()
    cols = st.columns(4)
    cols[0].metric("Questions indexed", f"{stats['questions']:,}")
    cols[1].metric("With answers", f"{stats['answered']:,}")
    cols[2].metric("With source link", f"{stats['with_source_url']:,}")
    cols[3].metric("TF-IDF vocabulary", f"{stats['tfidf_vocabulary']:,}")
    st.subheader("Search")
    search_block("home", show_k=False)


def similar_search() -> None:
    st.header("Similar Question Search")
    sample_banner()
    st.caption(f"Active method: **{config.METHODS[st.session_state['method']]}** "
               "(change it in the sidebar).")
    search_block("search")


def duplicate_detection() -> None:
    st.header("Duplicate Detection")
    sample_banner()
    method = st.session_state["method"]
    st.caption(f"Active method: **{config.METHODS[method]}** (change it in the sidebar).")
    service = st.session_state["service"]
    threshold = st.slider("Similarity threshold", 0.0, 1.0, config.DEFAULT_THRESHOLDS[method], 0.01,
                          key=f"thr_{method}",
                          help="Questions scoring at or above this value are flagged as potential duplicates. "
                               "Tune it on labelled data (Model Comparison page).")
    with st.form("dup_form"):
        query = st.text_input("Enter a new question", key="dup_query")
        submitted = st.form_submit_button("Check for duplicates")
    if submitted:
        if not query.strip():
            st.session_state.pop("last_query_dup", None)
            st.warning("Please enter a question first.")
            return
        st.session_state["last_query_dup"] = query
    query = st.session_state.get("last_query_dup")
    if not query:
        return
    try:
        with st.spinner("Comparing with existing questions..."):
            report = service.detect_duplicates(query, method, threshold)
    except ValueError as exc:
        st.error(str(exc))
        return
    notes(report.note, report.method_used, report.elapsed_ms)
    if report.is_potential_duplicate:
        st.warning(f"**{report.verdict}**: {len(report.matches)} existing question(s) score at or above "
                   f"{report.threshold:.2f}. Best match: {report.best_match.percent:.1f}% similar.")
        for r in report.matches:
            render_result(r, show_answer=True)
    else:
        best = report.best_match.percent if report.best_match else 0.0
        st.success(f"**{report.verdict}**: no existing question reaches {report.threshold:.2f} "
                   f"(closest is {best:.1f}% similar).")
        with st.expander("Closest existing questions"):
            for r in report.candidates:
                render_result(r, show_answer=False, inspect=False)
    st.caption(DUPLICATE_DISCLAIMER)
