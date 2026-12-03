"""Similar-question search and duplicate detection over an indexed dataset."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Callable

import numpy as np
import pandas as pd

from nlp.embedding_model import EmbeddingModel, EmbeddingUnavailableError
from nlp.preprocessing import Preprocessor, get_preprocessor
from nlp.similarity import cosine_scores, select_top_k
from nlp.tfidf_model import TfidfModel
from utils import config

REQUIRED_COLUMNS = ["question_id", "question_title", "question_body", "answer",
                    "source_url", "has_answer", "search_text"]

DUPLICATE_DISCLAIMER = ("A high similarity score suggests that two questions may ask the same thing, "
                        "but it does not guarantee that they are exact duplicates. Please review the "
                        "matched question before deciding.")

AnswersFn = Callable[[str, int], list]


@dataclass
class SearchResult:
    rank: int
    index: int
    question_id: str
    title: str
    body: str
    answer: str                      # best answer text ("" if none)
    source_url: str
    score: float
    has_answer: bool
    votes: int | None = None
    year: int | None = None
    answer_count: int = 0
    topic: int | None = None
    created: int | None = None                       # unix seconds
    answers: list = field(default_factory=list)      # [{"text", "votes"}], best first

    @property
    def percent(self) -> float:
        return round(max(0.0, min(1.0, self.score)) * 100, 1)


@dataclass
class SearchOutput:
    query: str
    results: list[SearchResult]
    method_requested: str
    method_used: str
    elapsed_ms: float
    note: str | None = None
    searched: int = 0                # how many questions were candidates after filters


@dataclass
class DuplicateReport:
    query: str
    threshold: float
    method_used: str
    is_potential_duplicate: bool
    best_match: SearchResult | None
    matches: list[SearchResult]          # candidates with score >= threshold
    candidates: list[SearchResult]       # top-K regardless of threshold
    elapsed_ms: float
    note: str | None = None
    disclaimer: str = DUPLICATE_DISCLAIMER

    @property
    def verdict(self) -> str:
        return "Potential duplicate" if self.is_potential_duplicate else "Looks like a new question"


class SearchService:
    def __init__(self, df: pd.DataFrame, embedding_model: EmbeddingModel | None = None,
                 preprocessor: Preprocessor | None = None, answers_fn: AnswersFn | None = None,
                 index_dir: Path | str | None = None, label: str = ""):
        if df is None or len(df) == 0:
            raise ValueError("The dataset is empty, nothing to index.")
        missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"Dataset is missing required columns: {missing}. Load it with "
                             "services.dataset_loader.load_dataset().")
        self.df = df.reset_index(drop=True)
        self.label = label
        self.pre = preprocessor or get_preprocessor()
        self.embedding_model = embedding_model or EmbeddingModel()
        self.answers_fn = answers_fn
        self.index_dir = Path(index_dir) if index_dir else None
        n = len(self.df)
        self.texts = self.df["search_text"].tolist()
        self.has_answer = self.df["has_answer"].to_numpy(dtype=bool)
        self.votes = self.df["votes"].to_numpy() if "votes" in self.df else None
        self.years = self.df["year"].to_numpy() if "year" in self.df else None
        self.index_notes: list[str] = []
        self._emb_matrix: np.ndarray | None = None
        self._emb_cached: bool | None = None
        self.embedding_error: str | None = None
        self.tfidf = TfidfModel(self.pre, min_df=2 if n > 50_000 else 1)
        self.tfidf_matrix = self._load_or_build_tfidf()

    # ------------------------------------------------------------ keyword index (TF-IDF)
    def _fingerprint(self) -> str:
        h = hashlib.sha1()
        h.update(self.pre.backend.encode())                  # index and queries must use the same preprocessing
        h.update(str(len(self.df)).encode())
        h.update("\x00".join(self.df["question_id"].astype(str)).encode("utf-8"))
        h.update("\x00".join(self.texts).encode("utf-8"))
        return h.hexdigest()

    def _load_or_build_tfidf(self):
        import joblib
        from scipy import sparse
        if self.index_dir is None:
            self.index_notes.append("keyword index built in memory")
            return self.tfidf.fit_transform(self.texts)
        fp = self._fingerprint()
        meta, vec_path, mat_path = (self.index_dir / "index_meta.json", self.index_dir / "tfidf_vectorizer.joblib",
                                    self.index_dir / "tfidf_matrix.npz")
        try:
            if meta.exists() and json.loads(meta.read_text())["fingerprint"] == fp:
                self.tfidf.vectorizer = joblib.load(vec_path)
                matrix = sparse.load_npz(mat_path).tocsr()
                self.index_notes.append("keyword index loaded from disk")
                return matrix
        except Exception:
            pass                                              # unreadable/stale -> rebuild
        matrix = self.tfidf.fit_transform(self.texts)
        try:
            self.index_dir.mkdir(parents=True, exist_ok=True)
            joblib.dump(self.tfidf.vectorizer, vec_path)
            sparse.save_npz(mat_path, matrix)
            meta.write_text(json.dumps({"fingerprint": fp, "rows": len(self.df)}))
            self.index_notes.append("keyword index built and saved")
        except OSError:
            self.index_notes.append("keyword index built (could not save to disk)")
        return matrix

    # ------------------------------------------------------------ semantic index (embeddings)
    def embedding_status(self) -> str:
        """'ready' (in memory) | 'cached' (on disk) | 'not_built' | 'unavailable'."""
        if self._emb_matrix is not None:
            return "ready"
        if self.embedding_error or not self.embedding_model.is_installed():
            return "unavailable"
        if self._emb_cached is None:
            self._emb_cached = self.embedding_model.is_cached(self.texts)
        return "cached" if self._emb_cached else "not_built"

    def ensure_embeddings(self, progress=None) -> bool:
        """Build (or load from the disk cache) the sentence-embedding index once."""
        if self._emb_matrix is not None:
            return True
        try:
            self._emb_matrix = self.embedding_model.encode(self.texts, cache=True, progress=progress)
            self.embedding_error = None
            self._emb_cached = True
            return True
        except EmbeddingUnavailableError as exc:
            self.embedding_error = str(exc)
            return False

    def resolve_method(self, method: str, progress=None) -> tuple[str, str | None]:
        if method not in config.METHODS:
            raise ValueError(f"Unknown method '{method}'. Choose one of {list(config.METHODS)}.")
        if method == "embeddings" and not self.ensure_embeddings(progress):
            return "tfidf", ("Semantic AI search is unavailable, so keyword search was used instead. "
                             f"{self.embedding_error}")
        return method, None

    def get_matrix(self, method: str):
        """Return (index matrix, method actually used, fallback note) -- used by clustering."""
        used, note = self.resolve_method(method)
        return (self._emb_matrix if used == "embeddings" else self.tfidf_matrix), used, note

    def stats(self) -> dict:
        from services.dataset_loader import dataset_stats
        out = dataset_stats(self.df)
        out["tfidf_vocabulary"] = self.tfidf.vocabulary_size
        out["embeddings_indexed"] = self._emb_matrix is not None
        out["answers_total"] = int(self.df["answer_count"].sum()) if "answer_count" in self.df else out["answered"]
        if self.years is not None:
            out["year_min"], out["year_max"] = int(self.years.min()), int(self.years.max())
        return out

    # ------------------------------------------------------------ scoring
    @staticmethod
    def _validate(query: str) -> str:
        if query is None or not str(query).strip():
            raise ValueError("Please enter a question first.")
        return str(query).strip()

    def _scores(self, query: str, method: str) -> np.ndarray:
        if method == "embeddings":
            return cosine_scores(self.embedding_model.encode([query]), self._emb_matrix)
        if not self.pre(query).strip():
            raise ValueError("Your question has no meaningful words left after preprocessing "
                             "(only stop-words/symbols). Please rephrase it.")
        return cosine_scores(self.tfidf.encode([query]), self.tfidf_matrix)

    def _answers(self, i: int, qid: str, limit: int) -> list:
        if self.answers_fn is not None:
            return self.answers_fn(qid, limit) if self.has_answer[i] and limit > 0 else []
        text = self.df.at[i, "answer"]
        return [{"text": text, "votes": None}] if text else []

    def _make(self, rank: int, i: int, score: float, answers_limit: int = 3) -> SearchResult:
        row = self.df.iloc[i]
        qid = str(row["question_id"])
        answers = self._answers(i, qid, answers_limit)
        get = lambda col, cast: cast(row[col]) if col in row.index and pd.notna(row[col]) else None
        return SearchResult(
            rank, int(i), qid, row["question_title"], row["question_body"],
            answers[0]["text"] if answers else "", row["source_url"], float(score), bool(row["has_answer"]),
            votes=get("votes", int), year=get("year", int), answer_count=get("answer_count", int) or 0,
            topic=get("topic", int), created=get("created", int), answers=answers)

    def _filter_mask(self, answered_only: bool, min_votes: int, year_range) -> np.ndarray | None:
        mask = None
        def both(m):
            return m if mask is None else (mask & m)
        if answered_only:
            mask = both(self.has_answer)
        if min_votes and self.votes is not None:
            mask = both(self.votes >= min_votes)
        if year_range and self.years is not None:
            mask = both((self.years >= year_range[0]) & (self.years <= year_range[1]))
        return mask

    # ------------------------------------------------------------ public API
    def search(self, query: str, method: str = "tfidf", top_k: int = config.DEFAULT_TOP_K,
               answered_only: bool = False, min_votes: int = 0, year_range=None,
               answers_per_result: int = 3, progress=None) -> SearchOutput:
        query = self._validate(query)
        used, note = self.resolve_method(method, progress)      # (index building is not timed)
        t0 = perf_counter()
        scores = self._scores(query, used)
        mask = self._filter_mask(answered_only, min_votes, year_range)
        idx = select_top_k(scores, top_k, mask=mask)
        idx = idx[scores[idx] > 0]                  # no overlap / no similarity at all -> not a match
        results = [self._make(r + 1, int(i), scores[i], answers_per_result) for r, i in enumerate(idx)]
        searched = int(mask.sum()) if mask is not None else len(self.df)
        return SearchOutput(query, results, method, used, (perf_counter() - t0) * 1000, note, searched)

    @staticmethod
    def duplicate_report(out: SearchOutput, threshold: float | None = None) -> DuplicateReport:
        """Turn a search result list into a duplicate verdict (threshold on cosine similarity)."""
        thr = config.DEFAULT_THRESHOLDS[out.method_used] if threshold is None else float(threshold)
        matches = [r for r in out.results if r.score >= thr]
        return DuplicateReport(out.query, thr, out.method_used, bool(matches),
                               out.results[0] if out.results else None, matches,
                               out.results, out.elapsed_ms, out.note)

    def detect_duplicates(self, query: str, method: str = "tfidf", threshold: float | None = None,
                          top_k: int = config.DEFAULT_TOP_K, progress=None) -> DuplicateReport:
        out = self.search(self._validate(query), method, top_k=max(top_k, 1), progress=progress)
        return self.duplicate_report(out, threshold)
