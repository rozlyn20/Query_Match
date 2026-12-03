"""Shared Streamlit helpers: state, caching, CSS and result rendering."""
from __future__ import annotations

import re

import streamlit as st

from nlp.embedding_model import EmbeddingModel
from services.dataset_loader import DatasetError, LoadResult, load_sample
from services.recommendation_service import RecommendationService
from services.search_service import SearchResult, SearchService
from utils import config


@st.cache_resource(show_spinner=False)
def get_embedding_model() -> EmbeddingModel:
    """One EmbeddingModel (weights load lazily on first use) shared by all sessions."""
    return EmbeddingModel()


def inject_css() -> None:
    css_path = config.ASSETS_DIR / "style.css"
    if css_path.exists():
        st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def set_dataset(load_result: LoadResult) -> None:
    """(Re)build the search index for a dataset and reset page state."""
    service = SearchService(load_result.questions, get_embedding_model())
    st.session_state["load_result"] = load_result
    st.session_state["service"] = service
    st.session_state["recommender"] = RecommendationService(service)
    st.session_state.pop("comparison", None)
    for key in [k for k in st.session_state if str(k).startswith("last_query_")]:
        del st.session_state[key]


def init_state() -> None:
    if "service" not in st.session_state:
        try:
            set_dataset(load_sample())
        except DatasetError as exc:
            st.error(f"Could not load the sample dataset: {exc}")
            st.stop()


def md_escape(text: str) -> str:
    """Escape Markdown so dataset text is shown literally."""
    return re.sub(r"([\\`*_{}\[\]<>()#+\-!|~$])", r"\\\1", str(text))


def safe_link(url: str) -> str:
    return url.replace(" ", "%20").replace(")", "%29").replace("(", "%28")


def render_result(r: SearchResult, show_answer: bool = True, label: str = "", inspect: bool = True) -> None:
    with st.container(border=True):
        st.markdown(f"**{label}{r.rank}. {md_escape(r.title)}**")
        st.progress(min(max(r.score, 0.0), 1.0), text=f"{r.percent:.1f}% similar")
        if show_answer:
            if r.has_answer:
                st.markdown("**Answer**")
                st.markdown(r.answer)
            else:
                st.caption("No answer is recorded for this question.")
        if r.source_url:
            st.markdown(f"[Open original discussion ↗]({safe_link(r.source_url)})")
        if not inspect:          # Streamlit does not allow an expander inside an expander
            return
        with st.expander("Inspect record"):
            st.markdown(f"**ID:** {md_escape(r.question_id)}  \n**Raw cosine score:** {r.score:.4f}  \n"
                        f"**Source:** {md_escape(r.source_url) if r.source_url else 'not available'}")
            if r.body:
                st.markdown("**Question body**")
                st.text(r.body)
            if r.has_answer and not show_answer:
                st.markdown("**Answer**")
                st.markdown(r.answer)


def notes(note: str | None, method_used: str, elapsed_ms: float) -> None:
    if note:
        st.warning(note)
    st.caption(f"Method: {config.METHODS[method_used]} · {elapsed_ms:.1f} ms")


def sample_banner() -> None:
    lr = st.session_state["load_result"]
    if lr.is_sample:
        st.markdown('<div class="qm-sample"><b>Sample data.</b> The bundled questions and answers are short '
                    'illustrative examples written for this demo, not real community discussions. '
                    'Upload your own CSV on the Dataset Management page.</div>', unsafe_allow_html=True)
