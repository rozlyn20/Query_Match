"""Search and 'Check a question' pages."""
from __future__ import annotations

from urllib.parse import quote

import streamlit as st

from services.recommendation_service import best_answer
from ui import components as c
from ui.state import Workspace
from utils import config

MODE_LABEL = {"embeddings": "Semantic AI (understands meaning)", "tfidf": "Keyword (matches words)"}


def md(html: str) -> None:
    st.markdown(html, unsafe_allow_html=True)


# ------------------------------------------------------------------ shared pieces
def default_mode(ws: Workspace) -> str:
    return "embeddings" if ws.service.embedding_status() in ("ready", "cached") else "tfidf"


def mode_picker(ws: Workspace, key: str, horizontal: bool = False) -> str:
    options = ["embeddings", "tfidf"]
    pref = st.session_state.get("mode_pref") or default_mode(ws)
    value = st.radio("Search mode", options, index=options.index(pref), format_func=MODE_LABEL.get, key=key,
                     horizontal=horizontal, help="Keyword search matches shared words. Semantic AI also finds "
                                                  "questions that mean the same thing in different words.")
    st.session_state["mode_pref"] = value
    return value


def semantic_gate(ws: Workspace, mode: str) -> bool:
    """True when the chosen mode can run now; otherwise explains what is needed."""
    if mode != "embeddings":
        return True
    svc = ws.service
    status = svc.embedding_status()
    if status in ("ready", "cached"):
        return True
    if status == "unavailable":
        reason = svc.embedding_error or "The 'sentence-transformers' package is not installed (pip install sentence-transformers)."
        st.warning("Semantic AI search is not available yet. " + reason + " Keyword search still works.")
        return False
    md(c.empty_state("The semantic index has not been built yet",
                     f"It encodes all {len(svc.texts):,} questions once (about 5 to 20 minutes on a laptop CPU) and is "
                     "then cached on disk. You can also run: python scripts/build_index.py --semantic"))
    if st.button("Build the semantic index now", key="build_semantic", type="primary"):
        bar = st.progress(0.0, text="Preparing the model...")
        ok = svc.ensure_embeddings(lambda d, t: bar.progress(d / t, text=f"Encoding questions: {d:,} of {t:,}"))
        if ok:
            st.rerun()
        st.error(svc.embedding_error)
    return False


def hero(ws: Workspace, prefix: str, headline: str, sub: str, button: str, placeholder: str,
         stats: bool = False, chips: bool = False) -> str:
    """Hero search form. Returns the active (submitted) query."""
    active, field = f"{prefix}_active", f"{prefix}_input"
    if active not in st.session_state:
        st.session_state[active] = st.query_params.get("q", "") if prefix == "s" else ""
        st.session_state[field] = st.session_state[active]
    with st.container(key="hero"):
        md(f"<h1>{c.esc(headline)}</h1><p class='qm-sub'>{c.esc(sub)}</p>")
        with st.form(f"{prefix}_form"):
            col_in, col_go = st.columns([6, 1.4])
            text = col_in.text_input("Your question", key=field, placeholder=placeholder, label_visibility="collapsed")
            go = col_go.form_submit_button(button, type="primary")
        if go:
            if text.strip():
                st.session_state[active] = text.strip()
                if prefix == "s":
                    st.query_params["q"] = text.strip()
            else:
                st.session_state[active] = ""
                st.warning("Type a question first.")
        if stats:
            s = ws.service.stats()
            parts = [f"<span><b>{s['questions']:,}</b>questions</span>"]
            if s.get("answers_total"):
                parts.append(f"<span><b>{c.fmt_num(s['answers_total'])}</b>answers</span>")
            if s.get("year_min") and s["year_max"] > s["year_min"]:
                parts.append(f"<span><b>{s['year_max'] - s['year_min'] + 1}</b>years of threads</span>")
            md(f"<div class='qm-herostats'>{''.join(parts)}</div>")
        if chips and not st.session_state[active]:
            titles = suggestions(ws)
            with st.container(key="chips"):
                for col, (i, t) in zip(st.columns(len(titles)), enumerate(titles)):
                    col.button(t if len(t) <= 52 else t[:50] + "...", key=f"chip_{prefix}_{i}", on_click=_pick,
                               args=(prefix, t))
    return st.session_state[active]


def _pick(prefix: str, title: str) -> None:
    st.session_state[f"{prefix}_input"] = title
    st.session_state[f"{prefix}_active"] = title
    if prefix == "s":
        st.query_params["q"] = title


def suggestions(ws: Workspace, n: int = 3) -> list[str]:
    key = f"sugg_{ws.kind}"
    if key not in st.session_state:
        if ws.store is not None:
            rows, _ = ws.store.browse(sort="top", min_votes=2000, answered_only=True, limit=40)
            titles = [t for t in rows["title"] if 20 <= len(t) <= 70 and c.featurable(t)][:n]
        else:
            titles = [t for t in ws.service.df.loc[ws.service.has_answer, "question_title"].head(n)]
        st.session_state[key] = titles
    return st.session_state[key]


def label_topics(ws: Workspace, results) -> None:
    for r in results:
        r.topic_label = ws.topics.get(r.topic) if r.topic is not None else None


# ------------------------------------------------------------------ landing blocks
def landing(ws: Workspace) -> None:
    from ui.state import to_results
    if ws.store is not None:
        rows, _ = ws.store.browse(sort="top", answered_only=True, limit=60)
        answers = ws.store.answers_many(rows["id"].tolist(), 1)
        keep = [i for i, r in zip(rows.index, rows.itertuples(index=False))
                if c.featurable(r.title, *(a["text"] for a in answers.get(r.id, [])))][:5]
        rows = rows.loc[keep]
        results = to_results(rows, answers)
        label_topics(ws, results)
        md(c.section_title("Popular right now", "The most upvoted questions, each with its top answer."))
        md(c.question_list([c.question_row(r, show_match=False, more_answers=0) for r in results]))
        if ws.topics:
            md(c.section_title("Browse by topic", "Themes discovered automatically from the questions."))
            with st.container(key="topics"):
                items = list(ws.topics.items())[:8]
                for row in range(0, len(items), 4):
                    for col, (tid, label) in zip(st.columns(4), items[row:row + 4]):
                        col.button(label, key=f"topic_{tid}", on_click=_goto_topic, args=(tid,))
    md(c.section_title("Why QueryMatch"))
    md(c.how_it_works())
    md(c.footer("Questions and answers come from AskReddit and belong to their authors; they can include strong language. "
                "QueryMatch is an independent project and is not affiliated with Reddit."))


def _goto_topic(tid: int) -> None:
    st.session_state["nav_page"] = "Explore"
    st.session_state["ex_topic"] = tid


# ------------------------------------------------------------------ Search page
def search_page(ws: Workspace) -> None:
    svc = ws.service
    q = hero(ws, "s", "Find the answer that was already given.",
             f"Search {len(svc.texts):,} questions by meaning, spot repeats before you post, and read the most "
             "upvoted answers.", "Search", "Ask anything, e.g. What movie scene made you cry?", stats=True, chips=True)
    if not q:
        landing(ws)
        return
    main, rail = st.columns([3, 1.05], gap="large")
    with rail, st.container(key="rail"):
        md('<div class="qm-rail-title">Search settings</div>')
        mode = mode_picker(ws, "mode_s")
        top_k = st.select_slider("Results", [5, 10, 20, 30], value=10, key="s_k")
        answered = st.toggle("Only questions with answers", key="s_ans")
        min_votes = st.select_slider("Minimum upvotes", [0, 10, 100, 1000, 10000], key="s_votes")
        years = None
        s = svc.stats()
        if s.get("year_min") and s["year_max"] > s["year_min"]:
            years = st.slider("Posted between", s["year_min"], s["year_max"], (s["year_min"], s["year_max"]), key="s_years")
            years = None if years == (s["year_min"], s["year_max"]) else years
        thr = st.slider("Duplicate threshold", 0.3, 0.95, config.DEFAULT_THRESHOLDS[mode], 0.01, key=f"s_thr_{mode}",
                        help="Questions at or above this similarity are flagged as possible repeats.")
    with main:
        if not semantic_gate(ws, mode):
            return
        try:
            with st.spinner("Searching..."):
                out = svc.search(q, mode, top_k, answered_only=answered, min_votes=min_votes, year_range=years)
        except ValueError as exc:
            st.error(str(exc))
            return
        if out.note:
            st.warning(out.note)
        label_topics(ws, out.results)
        used = out.method_used
        md(c.result_bar(q, len(out.results), out.searched, out.elapsed_ms, config.METHOD_SHORT[used]))
        if not out.results:
            md(c.empty_state("No matching questions", "Try fewer filters, lower the minimum upvotes, or rephrase your question."))
            return
        md(c.verdict_banner(svc.duplicate_report(out, thr)))
        best = best_answer(out.results)
        if best:
            md(c.best_answer_panel(best[0], best[1], used, best[2]))
        md(c.question_list([c.question_row(r, used) for r in out.results]))
    md(c.footer("Match percentages are cosine similarities, not probabilities. Answers are user-generated and unverified."))


# ------------------------------------------------------------------ Check a question
def check_page(ws: Workspace) -> None:
    svc = ws.service
    q = hero(ws, "c", "Before you post, check if it was already asked.",
             "Paste the question you plan to ask. QueryMatch looks for close matches and shows what people already answered.",
             "Check question", "Type your question here")
    if not q:
        md(c.empty_state("Nothing to check yet", "Enter a question above to see whether something similar exists."))
        return
    mode = mode_picker(ws, "mode_c", horizontal=True)
    thr = st.slider("Duplicate threshold", 0.3, 0.95, config.DEFAULT_THRESHOLDS[mode], 0.01, key=f"c_thr_{mode}",
                    help="Raise it for fewer, more certain matches. Lower it to catch looser rephrasings.")
    if not semantic_gate(ws, mode):
        return
    try:
        with st.spinner("Comparing with existing questions..."):
            out = svc.search(q, mode, 6, answers_per_result=3)
    except ValueError as exc:
        st.error(str(exc))
        return
    if out.note:
        st.warning(out.note)
    rep = svc.duplicate_report(out, thr)
    label_topics(ws, out.results)
    md(c.verdict_banner(rep))
    if rep.is_potential_duplicate:
        best = best_answer(rep.matches)
        if best:
            md(c.best_answer_panel(best[0], best[1], out.method_used, best[2]))
    elif ws.kind == "reddit":
        md(f'<a class="qm-cta" href="https://www.reddit.com/r/AskReddit/submit?title={quote(q)}" target="_blank" '
           f'rel="noopener noreferrer">{c.icon("ext", 16)}Post it on r/AskReddit</a>')
    md(c.section_title("Closest existing questions", "Sorted by similarity."))
    md(c.question_list([c.question_row(r, out.method_used) for r in out.results]))
    st.caption(rep.disclaimer)
