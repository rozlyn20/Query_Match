"""Dataset Management page."""
from __future__ import annotations

import streamlit as st

from services.dataset_loader import DatasetError, dataset_stats, load_dataset, load_sample
from ui.common import sample_banner, set_dataset
from utils import config

TEMPLATE = ("question_id,question_title,question_body,answer,source_url,is_duplicate\n"
            "1,How do I reset my password?,I forgot it,Use the 'Forgot password' link.,https://example.com/q/1,0\n")


def dataset_management() -> None:
    st.header("Dataset Management")
    lr = st.session_state["load_result"]
    sample_banner()
    stats = dataset_stats(lr.questions)
    cols = st.columns(4)
    cols[0].metric("Questions", f"{stats['questions']:,}")
    cols[1].metric("Answered", f"{stats['answered']:,}")
    cols[2].metric("Unanswered", f"{stats['unanswered']:,}")
    cols[3].metric("With source URL", f"{stats['with_source_url']:,}")
    st.caption(f"Current dataset: {lr.source_name or 'unnamed'} · labelled pairs available for evaluation: "
               f"{'yes (' + format(len(lr.pairs), ',') + ')' if lr.pairs is not None else 'no'}")
    st.dataframe(lr.questions[config.SCHEMA_COLUMNS].head(20), hide_index=True)

    st.subheader("Upload a dataset")
    with st.expander("Expected format"):
        st.markdown(
            "**Question/answer CSV** columns: `question_id`, `question_title`, `question_body`, `answer`, "
            "`source_url`, `is_duplicate` (only a title or body is mandatory; common aliases such as "
            "`title`, `body`, `url` are recognised).  \n"
            "**Labelled pairs** (Quora Question Pairs / GLUE-QQP): `question1`, `question2`, `is_duplicate` "
            "or `label`. Pair files contain no answers, so answer recommendation is unavailable for them.")
        st.download_button("Download CSV template", TEMPLATE, "querymatch_template.csv", "text/csv", key="dl_tpl")
    max_rows = st.number_input("Maximum rows to index", 100, 1_000_000, config.MAX_INDEX_ROWS, 1000, key="max_rows")
    up = st.file_uploader("CSV or TSV file", type=["csv", "tsv", "txt"], key="ds_upload")
    if up is not None:
        cache_key = (up.name, up.size, int(max_rows))
        if st.session_state.get("_pending_key") != cache_key:
            try:
                st.session_state["_pending"] = load_dataset(up, max_rows=int(max_rows))
                st.session_state["_pending_key"] = cache_key
            except DatasetError as exc:
                st.session_state.pop("_pending", None)
                st.session_state.pop("_pending_key", None)
                st.error(f"Validation failed: {exc}")
        pending = st.session_state.get("_pending")
        if pending is not None and st.session_state.get("_pending_key") == cache_key:
            st.success(f"Validated as a **{pending.kind}** file: {pending.report.get('rows_final', 0):,} questions, "
                       f"{pending.report.get('answered', 0):,} with answers.")
            for w in pending.warnings:
                st.warning(w)
            st.dataframe(pending.questions[config.SCHEMA_COLUMNS].head(20), hide_index=True)
            if st.button("Use this dataset and rebuild the index", key="ds_use"):
                with st.spinner("Building the TF-IDF index..."):
                    set_dataset(pending)
                st.success("Index rebuilt. Sentence embeddings are computed the first time you use them.")
                st.rerun()
    c1, c2 = st.columns(2)
    if c1.button("Rebuild index for the current dataset", key="ds_rebuild"):
        set_dataset(lr)
        st.success("Index rebuilt.")
    if c2.button("Reset to the bundled sample dataset", key="ds_reset"):
        set_dataset(load_sample())
        st.rerun()
