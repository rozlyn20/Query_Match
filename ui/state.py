"""Workspace selection and cached services (Reddit / sample / uploaded CSV)."""
from __future__ import annotations

from dataclasses import dataclass, field

import streamlit as st

from nlp.embedding_model import EmbeddingModel
from services.dataset_loader import DatasetError, LoadResult, load_sample
from services.recommendation_service import RecommendationService
from services.reddit_store import RedditStore
from services.search_service import SearchService, SearchResult
from utils import config

BLOCKED_TOPIC_WORDS = {"shit", "fuck", "fucking", "sex", "porn", "dick", "ass", "nsfw", "naked"}

@dataclass
class Workspace:
    kind: str                       # "reddit" | "sample" | "upload"
    label: str
    service: SearchService
    recommender: RecommendationService
    store: RedditStore | None = None
    load_result: LoadResult | None = None
    topics: dict = field(default_factory=dict)       # id -> label (presentable topics only)

    @property
    def pairs(self):
        return self.load_result.pairs if self.load_result else None


@st.cache_resource(show_spinner=False)
def get_embedding_model() -> EmbeddingModel:
    return EmbeddingModel()


def _topics(store: RedditStore) -> dict:
    out = {}
    for tid, label, size in store.topics().itertuples(index=False):
        words = {w.strip() for w in label.split(",")}
        if size >= 1000 and not (words & BLOCKED_TOPIC_WORDS):
            out[int(tid)] = label[:1].upper() + label[1:]
    return out


@st.cache_resource(show_spinner="Loading the AskReddit index. The first launch builds it and takes a minute...")
def _load_reddit(signature: tuple) -> Workspace:
    store = RedditStore(signature[0])
    svc = SearchService(store.frame(), get_embedding_model(), answers_fn=store.answers,
                        index_dir=config.REDDIT_INDEX_DIR, label="AskReddit")
    return Workspace("reddit", "AskReddit", svc, RecommendationService(svc), store=store, topics=_topics(store))


def reddit_available() -> bool:
    return RedditStore.exists()


def make_workspace(kind: str, load_result: LoadResult) -> Workspace:
    svc = SearchService(load_result.questions, get_embedding_model(), label=load_result.source_name)
    return Workspace(kind, load_result.source_name or kind, svc, RecommendationService(svc), load_result=load_result)


def set_upload(load_result: LoadResult) -> None:
    st.session_state["ws_upload"] = make_workspace("upload", load_result)
    st.session_state["workspace_kind"] = "upload"


def current_workspace() -> Workspace:
    kind = st.session_state.get("workspace_kind") or ("reddit" if reddit_available() else "sample")
    if kind == "reddit" and reddit_available():
        return _load_reddit(RedditStore().signature)
    if kind == "upload" and "ws_upload" in st.session_state:
        return st.session_state["ws_upload"]
    if "ws_sample" not in st.session_state:
        try:
            st.session_state["ws_sample"] = make_workspace("sample", load_sample())
        except DatasetError as exc:
            st.error(f"Could not load the sample dataset: {exc}")
            st.stop()
    return st.session_state["ws_sample"]


def to_results(rows, answers_map: dict) -> list[SearchResult]:
    """Rows from RedditStore.browse() -> SearchResult objects (no similarity score)."""
    out = []
    for i, r in enumerate(rows.itertuples(index=False), start=1):
        ans = answers_map.get(r.id, [])
        out.append(SearchResult(i, i, r.id, r.title, "", ans[0]["text"] if ans else "",
                                f"https://www.reddit.com/comments/{r.id}", 0.0, r.answer_count > 0,
                                votes=int(r.votes), year=int(r.year), answer_count=int(r.answer_count),
                                topic=None if r.topic < 0 else int(r.topic), created=int(r.created), answers=ans))
    return out
