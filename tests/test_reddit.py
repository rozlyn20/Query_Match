"""Tests for the AskReddit pipeline and the UI building blocks. Run: python -m tests.test_reddit"""
from __future__ import annotations

import sqlite3
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nlp.embedding_model import EmbeddingModel
from services.recommendation_service import best_answer
from services.reddit_store import RedditStore
from services.search_service import SearchResult, SearchService
from tests.fixtures import build_db, make_raw
from tests.test_core import fake_sentence_transformers
from ui import components as c


def _db():
    tmp = tempfile.TemporaryDirectory()
    return tmp, build_db(Path(tmp.name))


def test_etl_cleans_ids_quotes_and_answers():
    tmp, db = _db()
    with tmp:
        con = sqlite3.connect(db)
        ids = [r[0] for r in con.execute("select id from questions")]
        assert len(ids) == 48 and not any("/" in i for i in ids) and len(set(ids)) == 48
        assert con.execute("select count(*) from questions where title like '%\"\"%'").fetchone()[0] == 0
        assert con.execute("select count(*) from answers where text in ('[deleted]','')").fetchone()[0] == 0
        assert con.execute("select count(*) from answers where text like '%&amp;%'").fetchone()[0] == 0
        assert con.execute("select count(*) from answers where text like '%\" \"'").fetchone()[0] == 0     # stray wrapper removed
        assert con.execute("select count(*) from answers where text like 'Quoted wisdom about%.'").fetchone()[0] > 0
        assert con.execute("select max(cnt) from (select count(*) cnt from answers group by qid)").fetchone()[0] == 3
        # answer_count is the TOTAL of real answers (7 per answered question), not just the stored top 3
        assert con.execute("select max(answer_count) from questions").fetchone()[0] == 7
        assert con.execute("select count(*) from questions where answer_count=0").fetchone()[0] == 6
        top = con.execute("select votes from answers where qid=? order by rnk", (ids[0],)).fetchall()
        assert [v for (v,) in top] == sorted((v for (v,) in top), reverse=True)


def test_store_frame_browse_answers_topics():
    tmp, db = _db()
    with tmp:
        st = RedditStore(db)
        df = st.frame()
        assert df["votes"].is_monotonic_decreasing and df.source_url.str.startswith("https://www.reddit.com/comments/").all()
        rows, total = st.browse(answered_only=True, min_votes=100, sort="top", limit=5)
        assert total <= 48 and len(rows) <= 5 and (rows.votes >= 100).all() and (rows.answer_count > 0).all()
        many = st.answers_many(rows["id"].tolist(), 2)
        assert all(len(v) <= 2 for v in many.values())
        st.save_topics(df["question_id"].tolist(), np.arange(len(df)) % 3, {0: "a, b", 1: "c, d", 2: "e, f"})
        assert st.topics()["size"].sum() == len(df) and st.browse(topic=1)[1] == (len(df) + 1) // 3
        assert st.meta()["questions"] == 48


def test_search_with_store_filters_and_persisted_index():
    tmp, db = _db()
    with tmp:
        st = RedditStore(db)
        idx = Path(tmp.name) / "index"
        svc = SearchService(st.frame(), EmbeddingModel(model_name="x/none"), answers_fn=st.answers, index_dir=idx)
        assert "built" in svc.index_notes[-1]
        out = svc.search("what is the movie scene that made you cry", "tfidf", 5, answers_per_result=3)
        top = out.results[0]
        assert "movie" in top.title.lower() and top.votes is not None and top.year and top.created
        assert top.answers and top.answers[0]["votes"] >= top.answers[-1]["votes"]
        only = svc.search("movie scene cry", "tfidf", 10, answered_only=True, min_votes=2000, year_range=(2020, 2025))
        assert only.results and all(r.has_answer and r.votes >= 2000 and 2020 <= r.year <= 2025 for r in only.results)
        assert only.searched < len(svc.texts)
        again = SearchService(st.frame(), EmbeddingModel(model_name="x/none"), answers_fn=st.answers, index_dir=idx)
        assert "loaded from disk" in again.index_notes[-1]
        np.testing.assert_allclose(svc.search("quit smoking", "tfidf", 3).results[0].score,
                                   again.search("quit smoking", "tfidf", 3).results[0].score)
        df2 = st.frame(); df2.loc[0, "search_text"] = "completely different text now"      # stale index must not be reused
        assert "built" in SearchService(df2, EmbeddingModel(model_name="x/none"), answers_fn=st.answers, index_dir=idx).index_notes[-1]


def test_embedding_status_lifecycle_with_fake_model():
    tmp, db = _db()
    with tmp, fake_sentence_transformers():
        st = RedditStore(db)
        model = EmbeddingModel(cache_dir=Path(tmp.name) / "cache")
        svc = SearchService(st.frame(), model, answers_fn=st.answers)
        assert svc.embedding_status() == "not_built"
        seen = []
        assert svc.ensure_embeddings(lambda d, t: seen.append((d, t)))
        assert svc.embedding_status() == "ready" and seen[-1][0] == seen[-1][1] == len(svc.texts)
        fresh = SearchService(st.frame(), model, answers_fn=st.answers)
        assert fresh.embedding_status() == "cached"
        assert fresh.search("movie scene cry", "embeddings", 3).method_used == "embeddings"


def test_no_overlap_means_no_results():
    tmp, db = _db()
    with tmp:
        st = RedditStore(db)
        svc = SearchService(st.frame(), EmbeddingModel(model_name="x/none"), answers_fn=st.answers)
        assert svc.search("zzzz qqqq xxxx", "tfidf", 5).results == []
        assert all(r.score > 0 for r in svc.search("movie scene", "tfidf", 50).results)


def test_best_answer_rule():
    mk = lambda score, votes: SearchResult(1, 0, "i", "t", "", "x", "", score, True, answers=[{"text": "a", "votes": votes}])
    close_low, close_high, far = mk(0.9, 10), mk(0.8, 500), mk(0.3, 99999)
    r, a, n = best_answer([close_low, close_high, far])
    assert r is close_high and a["votes"] == 500 and n == 2          # far match is excluded despite its votes
    assert best_answer([mk(0.9, 5), mk(0.5, 900)])[0].score == 0.9      # 0.5 < 70% of 0.9: not a close match
    assert best_answer([SearchResult(1, 0, "i", "t", "", "", "", 0.9, False)]) is None


def test_featured_content_is_curated_but_search_is_not():
    featurable = c.featurable
    assert featurable("What is your favorite movie scene?", "The montage in Up")
    assert not featurable("Why are you holding onto last year's shit?") and not featurable("ok", "stupid-ass decision")
    assert featurable("What is a class or a glass assignment?")             # word boundaries: no false positives


def test_components_are_safe_and_single_line():
    evil = '<script>alert(1)</script> "quoted" & **md**'
    r = SearchResult(1, 0, "x", evil, "", "", "javascript:alert(1)", 0.7, True, votes=1500, year=2020, answer_count=2,
                     created=1600000000, answers=[{"text": evil + "\n\nsecond", "votes": 9}, {"text": evil, "votes": 1}])
    r.topic_label = evil
    for html in (c.question_row(r, "tfidf"), c.best_answer_panel(r, r.answers[0], "tfidf", 2),
                 c.stat_tiles([(evil, evil, evil)]), c.empty_state(evil, evil), c.result_bar(evil, 1, 2, 3.0, evil)):
        assert "<script" not in html and "javascript:" not in html and "\n" not in html and "\r" not in html
    assert 'href="https://x.org/a b"' not in c.question_row(
        SearchResult(1, 0, "x", "t", "", "", "https://x.org/a b", 0.5, False), "tfidf")
    assert [c.fmt_num(n) for n in (7, 999, 1000, 1250, 12400, 221856, 2_500_000)] == ["7", "999", "1k", "1.2k", "12k", "221k", "2.5M"]
    assert c.match_band("tfidf", 0.7) == "strong" and c.match_band("embeddings", 0.7) == "good" and c.match_band("tfidf", 0.1) == "related"
    assert c.match_meter("tfidf", 0.0).count('class="on"') == 0 and c.match_meter("tfidf", 1.0).count('class="on"') == 5


if __name__ == "__main__":
    failed = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn(); print(f"PASS  {name}")
            except Exception as exc:
                import traceback; traceback.print_exc()
                failed += 1; print(f"FAIL  {name}: {type(exc).__name__}: {exc}")
    print("\nALL REDDIT TESTS PASSED" if not failed else f"\n{failed} FAILED")
    sys.exit(1 if failed else 0)
