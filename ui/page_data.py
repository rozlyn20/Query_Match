"""Data page: workspace overview, index status, imports."""
from __future__ import annotations

import streamlit as st

from services.dataset_loader import DatasetError, dataset_stats, load_dataset
from ui import components as c
from ui.page_search import md
from ui.state import Workspace, reddit_available, set_upload
from utils import config

TEMPLATE = ("question_id,question_title,question_body,answer,source_url,is_duplicate\n"
            "1,How do I reset my password?,I forgot it,Use the 'Forgot password' link.,https://example.com/q/1,0\n")


def onboarding() -> str:
    return c.compact(f"""<div class="qm-onboard"><h2>Add the AskReddit dataset</h2>
    <p>QueryMatch found no AskReddit database yet, so it is showing a small sample. Build it once from your two CSV exports:</p>
    <code>python scripts/build_reddit_dataset.py --questions reddit_questions_csv.zip --answers reddit_answers_csv.zip</code>
    <code>python scripts/build_index.py</code>
    <p>Then restart the app. Optional: add --semantic to the second command for meaning-based search.</p></div>""")


def data_page(ws: Workspace) -> None:
    md('<h1 style="margin:6px 0 2px;font:700 2rem var(--f-display)">Data</h1>'
       '<p class="qm-h2-sub">Workspaces, search indexes and imports.</p>')
    kinds = {"reddit": "AskReddit (full dataset)", "sample": "Sample data", "upload": "Your uploaded CSV"}
    available = [k for k in kinds if (k == "reddit" and reddit_available()) or k == "sample" or (k == "upload" and "ws_upload" in st.session_state)]
    if not reddit_available():
        md(onboarding())
    if len(available) > 1:
        choice = st.radio("Workspace", available, index=available.index(ws.kind) if ws.kind in available else 0,
                          format_func=kinds.get, horizontal=True, key="ws_choice")
        if choice != ws.kind:
            st.session_state["workspace_kind"] = choice
            st.rerun()
    svc, s = ws.service, ws.service.stats()
    items = [(f"{s['questions']:,}", "Questions", ""), (f"{s['answered']:,}", "With answers", f"{s['unanswered']:,} without")]
    if s.get("answers_total"):
        items.append((c.fmt_num(s["answers_total"]), "Answers in total", "top 5 stored per question" if ws.store else ""))
    if s.get("year_min"):
        items.append((f"{s['year_min']} to {s['year_max']}", "Posted", ""))
    md(c.stat_tiles(items))
    if ws.kind == "sample":
        md('<div class="qm-verdict dup"><div><b>Sample data</b><p>Short illustrative questions and answers written for this demo. '
           'They are not real community discussions.</p></div></div>')

    md(c.section_title("Search indexes"))
    md(c.status_row("Keyword (TF-IDF)", f"{svc.tfidf.vocabulary_size:,} terms. {svc.index_notes[-1] if svc.index_notes else ''}", "Ready", "ok"))
    status = svc.embedding_status()
    badge, kind = {"ready": ("Ready", "ok"), "cached": ("Cached on disk", "ok"), "not_built": ("Not built", "todo"),
                   "unavailable": ("Unavailable", "off")}[status]
    detail = {"unavailable": svc.embedding_error or "Install sentence-transformers to enable it.",
              "not_built": "Encodes every question once, then reuses the saved vectors."}.get(status, f"{config.EMBEDDING_MODEL_NAME}, 384 dimensions.")
    md(c.status_row("Semantic AI (MiniLM)", detail, badge, kind))
    if status == "not_built" and st.button("Build the semantic index", key="build_semantic_data", type="primary"):
        bar = st.progress(0.0, text="Preparing the model...")
        if svc.ensure_embeddings(lambda d, t: bar.progress(d / t, text=f"Encoding questions: {d:,} of {t:,}")):
            st.rerun()
        st.error(svc.embedding_error)

    if ws.store is not None:
        meta = ws.store.meta()
        md(c.section_title("Questions per year"))
        st.bar_chart(ws.store.year_counts().set_index("year"), color="#4338CA")
        st.caption(f"Built {meta.get('built_at', '')} from {meta.get('source_questions', '')} and {meta.get('source_answers', '')}: "
                   f"{meta.get('answers_scanned', 0):,} answers scanned, {meta.get('answers_stored', 0):,} stored.")

    md(c.section_title("Import your own data", "A CSV of questions and answers, or labelled pairs for evaluation."))
    with st.expander("Expected format"):
        st.markdown("**Questions and answers:** `question_title` (or `title`), optional `question_body`, `answer`, `source_url`, "
                    "`is_duplicate`.  \n**Labelled pairs:** `question1`, `question2`, `is_duplicate` or `label` (Quora Question Pairs, GLUE-QQP).")
        st.download_button("Download a CSV template", TEMPLATE, "querymatch_template.csv", "text/csv", key="dl_tpl")
    max_rows = st.number_input("Maximum questions to index", 100, 1_000_000, config.MAX_INDEX_ROWS, 1000, key="max_rows")
    up = st.file_uploader("CSV or TSV file", type=["csv", "tsv", "txt"], key="ds_upload")
    if up is not None:
        key = (up.name, up.size, int(max_rows))
        if st.session_state.get("_pending_key") != key:
            try:
                st.session_state["_pending"], st.session_state["_pending_key"] = load_dataset(up, max_rows=int(max_rows)), key
            except DatasetError as exc:
                st.session_state.pop("_pending", None)
                st.session_state.pop("_pending_key", None)
                st.error(f"This file cannot be used: {exc}")
        pending = st.session_state.get("_pending")
        if pending is not None and st.session_state.get("_pending_key") == key:
            st.success(f"Valid {pending.kind} file: {pending.report.get('rows_final', 0):,} questions, "
                       f"{pending.report.get('answered', 0):,} with answers.")
            for w in pending.warnings:
                st.warning(w)
            st.dataframe(pending.questions[config.SCHEMA_COLUMNS].head(15), hide_index=True)
            if st.button("Use this dataset", key="ds_use", type="primary"):
                with st.spinner("Building the keyword index..."):
                    set_upload(pending)
                st.rerun()
