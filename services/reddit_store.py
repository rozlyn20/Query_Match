"""Read access to the AskReddit SQLite database built by scripts/build_reddit_dataset.py."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from utils import config

REDDIT_URL = "https://www.reddit.com/comments/{id}"
SORTS = {"top": "votes DESC, id", "new": "created DESC, id", "discussed": "answer_count DESC, id"}


class RedditStore:
    def __init__(self, path: Path | str | None = None):
        self.path = Path(path or config.REDDIT_DB_PATH)
        if not self.path.exists():
            raise FileNotFoundError(f"Reddit database not found: {self.path}")

    @staticmethod
    def exists(path: Path | str | None = None) -> bool:
        return Path(path or config.REDDIT_DB_PATH).exists()

    def _con(self, write: bool = False) -> sqlite3.Connection:
        if write:
            return sqlite3.connect(self.path)
        return sqlite3.connect(f"{self.path.resolve().as_uri()}?mode=ro", uri=True, check_same_thread=False)

    def _query(self, sql: str, params=()) -> pd.DataFrame:
        con = self._con()
        try:
            return pd.read_sql_query(sql, con, params=params)
        finally:
            con.close()

    @property
    def signature(self) -> tuple:
        """Changes whenever the database file is rebuilt (used as a cache key)."""
        st = self.path.stat()
        return (str(self.path), st.st_mtime_ns, st.st_size)

    # ----------------------------------------------------------- bulk access
    def frame(self) -> pd.DataFrame:
        """All questions in the schema SearchService expects (answers are fetched on demand)."""
        df = self._query("SELECT id, title, votes, created, year, answer_count, topic "
                         "FROM questions ORDER BY votes DESC, id")
        out = pd.DataFrame({
            "question_id": df["id"], "question_title": df["title"], "question_body": "", "answer": "",
            "source_url": REDDIT_URL.replace("{id}", "") + df["id"], "is_duplicate": np.nan,
            "group_id": "", "has_answer": df["answer_count"] > 0, "search_text": df["title"],
            "votes": df["votes"], "created": df["created"], "year": df["year"],
            "answer_count": df["answer_count"], "topic": df["topic"],
        })
        return out

    def meta(self) -> dict:
        df = self._query("SELECT key, value FROM meta")
        return {k: json.loads(v) for k, v in zip(df["key"], df["value"])}

    def topics(self) -> pd.DataFrame:
        try:
            return self._query("SELECT id, label, size FROM topics ORDER BY size DESC")
        except Exception:
            return pd.DataFrame(columns=["id", "label", "size"])

    # ----------------------------------------------------------- answers
    def answers(self, qid: str, limit: int = 5) -> list[dict]:
        df = self._query("SELECT text, votes FROM answers WHERE qid = ? ORDER BY rnk LIMIT ?", (qid, int(limit)))
        return df.to_dict("records")

    def answers_many(self, qids: list[str], limit_each: int = 1) -> dict[str, list[dict]]:
        if not qids:
            return {}
        marks = ",".join("?" * len(qids))
        df = self._query(f"SELECT qid, text, votes FROM answers WHERE qid IN ({marks}) AND rnk < ? "
                         "ORDER BY qid, rnk", (*qids, int(limit_each)))
        out: dict[str, list[dict]] = {}
        for qid, text, votes in zip(df["qid"], df["text"], df["votes"]):
            out.setdefault(qid, []).append({"text": text, "votes": int(votes)})
        return out

    # ----------------------------------------------------------- browsing
    def browse(self, topic: int | None = None, year: int | None = None, min_votes: int = 0,
               answered_only: bool = False, sort: str = "top", limit: int = 20, offset: int = 0):
        where, params = ["votes >= ?"], [int(min_votes)]
        if topic is not None:
            where.append("topic = ?"); params.append(int(topic))
        if year is not None:
            where.append("year = ?"); params.append(int(year))
        if answered_only:
            where.append("answer_count > 0")
        clause = " AND ".join(where)
        order = SORTS.get(sort, SORTS["top"])
        total = int(self._query(f"SELECT COUNT(*) AS n FROM questions WHERE {clause}", params)["n"][0])
        rows = self._query(f"SELECT id, title, votes, created, year, answer_count, topic FROM questions "
                           f"WHERE {clause} ORDER BY {order} LIMIT ? OFFSET ?", (*params, int(limit), int(offset)))
        return rows, total

    def year_counts(self) -> pd.DataFrame:
        return self._query("SELECT year, COUNT(*) AS questions FROM questions GROUP BY year ORDER BY year")

    def vote_buckets(self) -> pd.DataFrame:
        return self._query(
            "SELECT CASE WHEN votes < 10 THEN '0-9' WHEN votes < 100 THEN '10-99' WHEN votes < 1000 THEN '100-999' "
            "WHEN votes < 10000 THEN '1k-9.9k' ELSE '10k+' END AS bucket, COUNT(*) AS questions "
            "FROM questions GROUP BY bucket")

    # ----------------------------------------------------------- writing (build script only)
    def save_topics(self, ids: list[str], assignment: np.ndarray, labels: dict[int, str]) -> None:
        con = self._con(write=True)
        try:
            con.execute("DROP TABLE IF EXISTS topics")
            con.execute("CREATE TABLE topics(id INTEGER PRIMARY KEY, label TEXT, size INTEGER)")
            sizes = np.bincount(assignment[assignment >= 0], minlength=len(labels))
            con.executemany("INSERT INTO topics VALUES (?, ?, ?)",
                            [(int(t), lbl, int(sizes[t])) for t, lbl in labels.items()])
            con.executemany("UPDATE questions SET topic = ? WHERE id = ?",
                            [(int(a), i) for a, i in zip(assignment, ids)])
            con.execute("CREATE INDEX IF NOT EXISTS ix_q_topic ON questions(topic)")
            con.commit()
        finally:
            con.close()
