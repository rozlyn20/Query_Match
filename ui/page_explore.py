"""Explore page: browse by topic, year and popularity."""
from __future__ import annotations

import streamlit as st

from ui import components as c
from ui.page_search import label_topics, md
from ui.state import Workspace, to_results

PAGE_SIZE = 15
SORT_LABEL = {"top": "Most upvoted", "new": "Newest", "discussed": "Most answers"}


def explore_page(ws: Workspace) -> None:
    md('<h1 style="margin:6px 0 2px;font:700 2rem var(--f-display)">Explore</h1>'
       '<p class="qm-h2-sub">Browse every question by topic, year and popularity.</p>')
    if ws.store is None:
        md(c.empty_state("Explore needs the AskReddit workspace",
                         "Build it with scripts/build_reddit_dataset.py, then switch workspace on the Data page."))
        return
    years = ws.store.year_counts()["year"].tolist()
    topic_ids = [None] + list(ws.topics)
    with st.container(key="filters"):
        a, b, d = st.columns(3)
        topic = a.selectbox("Topic", topic_ids, format_func=lambda t: "All topics" if t is None else ws.topics[t], key="ex_topic")
        sort = b.selectbox("Sort by", list(SORT_LABEL), format_func=SORT_LABEL.get, key="ex_sort")
        year = d.selectbox("Year", [None] + years[::-1], format_func=lambda y: "Any year" if y is None else str(y), key="ex_year")
        e, f = st.columns([3, 2])
        min_votes = e.select_slider("Minimum upvotes", [0, 10, 100, 1000, 10000], key="ex_minv")
        answered = f.toggle("Only questions with answers", key="ex_ans")
    sig = (topic, sort, year, min_votes, answered)
    if st.session_state.get("ex_sig") != sig:
        st.session_state["ex_sig"], st.session_state["ex_page"] = sig, 0
    page = st.session_state.get("ex_page", 0)
    rows, total = ws.store.browse(topic, year, min_votes, answered, sort, PAGE_SIZE, page * PAGE_SIZE)
    if total == 0:
        md(c.empty_state("No questions match these filters", "Lower the minimum upvotes or choose another topic or year."))
        return
    results = to_results(rows, ws.store.answers_many(rows["id"].tolist(), 2))
    label_topics(ws, results)
    pages = (total + PAGE_SIZE - 1) // PAGE_SIZE
    md(f'<div class="qm-resultbar"><h2>{total:,} questions</h2><span>Page {page + 1} of {pages:,}</span></div>')
    md(c.question_list([c.question_row(r, show_match=False, more_answers=1) for r in results]))
    prev_col, mid, next_col = st.columns([1, 2, 1])
    if prev_col.button("Previous page", key="ex_prev", disabled=page == 0):
        st.session_state["ex_page"] = page - 1
        st.rerun()
    mid.markdown(f'<div class="qm-pager">Showing {page * PAGE_SIZE + 1:,} to {min(total, (page + 1) * PAGE_SIZE):,}</div>',
                 unsafe_allow_html=True)
    if next_col.button("Next page", key="ex_next", disabled=page + 1 >= pages):
        st.session_state["ex_page"] = page + 1
        st.rerun()
