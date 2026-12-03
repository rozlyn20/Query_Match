"""Create the AskReddit SQLite database from raw question and answer files.

Usage:
python scripts/build_reddit_dataset.py --questions questions.zip --answers answers.zip
"""
from __future__ import annotations

import argparse
import html
import io
import json
import re
import sqlite3
import sys
import time
import zipfile
from contextlib import contextmanager
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils import config  # noqa: E402

PLACEHOLDERS = {"[deleted]", "[removed]", ""}


@contextmanager
def open_csv(path: Path):
    path = Path(path)
    if path.suffix.lower() == ".zip":
        zf = zipfile.ZipFile(path)
        names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        if not names:
            raise SystemExit(f"No .csv file found inside {path}")
        with zf.open(names[0]) as fh:
            yield io.BufferedReader(fh, 1 << 20)
    else:
        with open(path, "rb") as fh:
            yield fh


def clean_id(s: pd.Series) -> pd.Series:
    return s.str.strip().str.rstrip("/").str.lower()


def clean_text(s: pd.Series) -> pd.Series:
    s = s.str.replace('""', '"', regex=False)
    # ~2.5% of answers were scraped as  "text" "  (whole answer wrapped in quotes + a stray trailing ' "')
    s = s.str.replace(r'^"(.*)" "\s*$', r"\1", regex=True, flags=re.DOTALL)
    amp = s.str.contains("&", regex=False)
    if amp.any():
        s = s.copy()
        s[amp] = s[amp].map(html.unescape)
    return s.str.replace(r"\s+", " ", regex=True).str.strip()


def load_questions(path, max_questions: int | None) -> pd.DataFrame:
    with open_csv(path) as fh:
        q = pd.read_csv(fh, sep=";", dtype=str, keep_default_na=False)
    missing = {"id", "text", "votes", "timestamp"} - set(q.columns)
    if missing:
        raise SystemExit(f"Questions file is missing columns {sorted(missing)}; found {list(q.columns)}")
    q = pd.DataFrame({
        "id": clean_id(q["id"]), "title": clean_text(q["text"]),
        "votes": pd.to_numeric(q["votes"], errors="coerce"),
        "created": pd.to_numeric(q["timestamp"], errors="coerce"),
    })
    before = len(q)
    q = q[(q.title != "") & (q.id != "") & q.votes.notna() & q.created.notna()]
    q = q.drop_duplicates("id")
    print(f"questions: {before:,} read, {len(q):,} kept ({before - len(q):,} dropped as empty/invalid/duplicate id)")
    q["votes"] = q["votes"].astype("int64")
    q["created"] = q["created"].astype("int64")
    q["year"] = pd.to_datetime(q["created"], unit="s").dt.year.astype("int64")
    q = q.sort_values(["votes", "id"], ascending=[False, True], kind="stable")
    if max_questions:
        q = q.head(max_questions)
        print(f"          limited to the {len(q):,} most upvoted questions (--max-questions)")
    return q.reset_index(drop=True)


def load_answers(path, qids: set[str], top_n: int, chunksize: int = 400_000):
    counts: dict[str, int] = {}
    kept: list[pd.DataFrame] = []
    total = 0
    t0 = time.time()

    def consolidate(frames):
        df = pd.concat(frames, ignore_index=True).sort_values("votes", ascending=False, kind="stable")
        return [df.groupby("qid", sort=False).head(top_n)]

    with open_csv(path) as fh:
        for chunk in pd.read_csv(fh, sep=";", dtype=str, keep_default_na=False, chunksize=chunksize,
                                 on_bad_lines="skip"):
            if "q_id" not in chunk.columns or "text" not in chunk.columns:
                raise SystemExit(f"Answers file needs columns q_id, text, votes; found {list(chunk.columns)}")
            total += len(chunk)
            df = pd.DataFrame({"qid": clean_id(chunk["q_id"]), "text": chunk["text"],
                               "votes": pd.to_numeric(chunk["votes"], errors="coerce")})
            df = df[df.qid.isin(qids) & df.votes.notna()]
            stripped = df.text.str.strip()
            df = df[~stripped.isin(PLACEHOLDERS)]
            for qid, n in df.qid.value_counts().items():
                counts[qid] = counts.get(qid, 0) + int(n)
            df = df.sort_values("votes", ascending=False, kind="stable").groupby("qid", sort=False).head(top_n)
            kept.append(df)
            if len(kept) >= 8:
                kept = consolidate(kept)
            print(f"\r  answers scanned: {total:>9,}  ({time.time() - t0:4.0f}s)", end="", flush=True)
    print()
    top = consolidate(kept)[0] if kept else pd.DataFrame(columns=["qid", "text", "votes"])
    top["text"] = clean_text(top["text"])
    top = top[top.text != ""]
    top["votes"] = top["votes"].astype("int64")
    top = top.sort_values(["qid", "votes"], ascending=[True, False], kind="stable")
    top["rnk"] = top.groupby("qid").cumcount()
    return top[["qid", "rnk", "text", "votes"]].reset_index(drop=True), counts, total


def write_db(db_path: Path, q: pd.DataFrame, a: pd.DataFrame, meta: dict) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()
    con = sqlite3.connect(db_path)
    q.to_sql("questions", con, index=False, chunksize=50_000)
    a.to_sql("answers", con, index=False, chunksize=50_000)
    con.execute("CREATE UNIQUE INDEX ix_q_id ON questions(id)")
    con.execute("CREATE INDEX ix_q_votes ON questions(votes DESC)")
    con.execute("CREATE INDEX ix_q_year ON questions(year)")
    con.execute("CREATE INDEX ix_a_qid ON answers(qid, rnk)")
    con.execute("CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT)")
    con.executemany("INSERT INTO meta VALUES (?, ?)", [(k, json.dumps(v)) for k, v in meta.items()])
    con.commit()
    con.execute("VACUUM")
    con.close()


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--questions", required=True)
    ap.add_argument("--answers", required=True)
    ap.add_argument("--out", default=str(config.REDDIT_DB_PATH))
    ap.add_argument("--top-answers", type=int, default=config.TOP_ANSWERS_STORED,
                    help="answers stored per question (highest upvotes first)")
    ap.add_argument("--max-questions", type=int, default=None,
                    help="optional: keep only the N most upvoted questions (faster semantic indexing)")
    args = ap.parse_args(argv)

    t0 = time.time()
    q = load_questions(args.questions, args.max_questions)
    a, counts, scanned = load_answers(args.answers, set(q["id"]), args.top_answers)
    q["answer_count"] = q["id"].map(counts).fillna(0).astype("int64")
    q["topic"] = -1
    meta = {
        "source_questions": Path(args.questions).name, "source_answers": Path(args.answers).name,
        "built_at": time.strftime("%Y-%m-%d %H:%M:%S"), "questions": len(q),
        "answers_scanned": scanned, "answers_stored": len(a), "top_answers_per_question": args.top_answers,
        "questions_with_answers": int((q.answer_count > 0).sum()),
        "year_min": int(q.year.min()), "year_max": int(q.year.max()),
    }
    write_db(Path(args.out), q, a, meta)
    mb = Path(args.out).stat().st_size / 1e6
    print(f"done in {time.time() - t0:.0f}s: {len(q):,} questions, {len(a):,} stored answers "
          f"({scanned:,} scanned) -> {args.out} ({mb:.0f} MB)")


if __name__ == "__main__":
    main()
