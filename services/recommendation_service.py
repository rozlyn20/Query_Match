"""Answer recommendation: only records that actually contain an answer are returned."""
from __future__ import annotations

from dataclasses import dataclass

from services.search_service import SearchOutput, SearchService
from utils import config


@dataclass
class Recommendation:
    output: SearchOutput
    answered_available: int
    message: str | None = None


class RecommendationService:
    def __init__(self, search_service: SearchService):
        self.search = search_service

    def recommend(self, query: str, method: str = "tfidf", top_k: int = config.DEFAULT_TOP_K, **filters) -> Recommendation:
        n_answered = int(self.search.has_answer.sum())
        if n_answered == 0:
            # Still validate the query so the caller gets consistent errors.
            self.search._validate(query)
            empty = SearchOutput(str(query).strip(), [], method, method, 0.0)
            return Recommendation(empty, 0, "This dataset contains no answers, so no answer can be recommended.")
        out = self.search.search(query, method, top_k=top_k, answered_only=True, **filters)
        msg = None
        if len(out.results) < top_k:
            msg = f"Only {n_answered} answered question(s) exist in this dataset."
        return Recommendation(out, n_answered, msg)


def best_answer(results, tolerance: float = 0.7):
    """The most upvoted answer among the CLOSE matches (score >= tolerance x best score).

    Returns (result, answer_dict, number_of_close_matches) or None. Transparent rule: relevance decides which questions
    qualify, community upvotes decide which of their answers is shown first.
    """
    candidates = [r for r in results if r.answers]
    if not candidates:
        return None
    top = max(r.score for r in candidates)
    close = [r for r in candidates if r.score >= tolerance * top]
    pairs = [(r, a) for r in close for a in r.answers[:1]]            # each question's top answer
    result, answer = max(pairs, key=lambda p: (p[1].get("votes") or 0, p[0].score))
    return result, answer, len(close)
