"""Dataset loading, validation and cleaning.

Supports
  * a question/answer table (columns may use common aliases such as Title, Body,
    Answer, URL ...; Stack Exchange style exports work after scripts/convert_stackexchange.py)
  * labelled question PAIRS (Quora Question Pairs: question1, question2, is_duplicate;
    GLUE-QQP uses `label` instead of `is_duplicate` -- also handled)

Everything is normalised to the schema in utils.config.SCHEMA_COLUMNS plus the
helper columns `has_answer` and `search_text`.
"""
from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from nlp.preprocessing import strip_html
from utils import config


class DatasetError(ValueError):
    """Raised with a user-friendly message when a dataset cannot be used."""


ALIASES = {
    "question_id": ["question_id", "id", "qid", "post_id", "questionid", "idx"],
    "question_title": ["question_title", "title", "question", "questiontitle", "query", "text"],
    "question_body": ["question_body", "body", "question_text", "content", "description", "details"],
    "answer": ["answer", "accepted_answer", "answer_body", "answer_text", "response", "best_answer"],
    "source_url": ["source_url", "url", "link", "permalink", "source"],
    "is_duplicate": ["is_duplicate", "duplicate", "label"],
}
PAIR_LABELS = ["is_duplicate", "label", "duplicate"]
NULL_STRINGS = {"", "nan", "none", "null", "n/a", "na", "nil", "-"}


@dataclass
class LoadResult:
    kind: str                                  # "questions" or "pairs"
    questions: pd.DataFrame                    # clean question table (always available)
    pairs: pd.DataFrame | None = None          # labelled pairs, if present / derivable
    warnings: list[str] = field(default_factory=list)
    report: dict = field(default_factory=dict)
    source_name: str = ""
    is_sample: bool = False


# ------------------------------------------------------------------ reading
def _read_bytes(source) -> tuple[bytes, str]:
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise DatasetError(f"File not found: {path}")
        return path.read_bytes(), path.name
    name = getattr(source, "name", "uploaded file")
    if hasattr(source, "getvalue"):
        return source.getvalue(), name
    if hasattr(source, "read"):
        data = source.read()
        return (data.encode("utf-8") if isinstance(data, str) else data), name
    raise DatasetError("Unsupported data source.")


def _read_table(source) -> tuple[pd.DataFrame, list[str], int, str]:
    raw, name = _read_bytes(source)
    warnings: list[str] = []
    if not raw.strip():
        raise DatasetError("The file is empty.")
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
        warnings.append("File is not UTF-8; it was read as latin-1, some characters may look odd.")
    if name.lower().endswith(".tsv"):
        sep = "\t"
    else:
        try:
            sep = csv.Sniffer().sniff(text[:4096], delimiters=",;\t|").delimiter
        except csv.Error:
            sep = ","
    bad: list = []
    try:
        df = pd.read_csv(io.StringIO(text), sep=sep, engine="python", dtype=str,
                         keep_default_na=False, on_bad_lines=lambda row: bad.append(row))
    except pd.errors.EmptyDataError as exc:
        raise DatasetError("The file has no readable rows.") from exc
    except Exception as exc:
        raise DatasetError(f"Could not parse the file as CSV/TSV: {exc}") from exc
    if len(bad):
        warnings.append(f"{len(bad)} malformed row(s) were skipped.")
    return df, warnings, len(bad), name


def _norm(col: object) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(col).strip().lower()).strip("_")


def _rename_with_aliases(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [_norm(c) for c in df.columns]
    df = df.loc[:, ~df.columns.duplicated()]
    rename, used = {}, set()
    for target, aliases in ALIASES.items():
        for alias in aliases:
            if alias in df.columns and alias not in used and target not in df.columns:
                rename[alias] = target
                used.add(alias)
                break
    return df.rename(columns=rename)


# ------------------------------------------------------------------ cleaning
def _clean_text(series: pd.Series) -> pd.Series:
    s = series.fillna("").astype(str).map(lambda x: strip_html(x).strip())
    return s.mask(s.str.lower().isin(NULL_STRINGS), "")


def _to_flag(series: pd.Series) -> pd.Series:
    mapping = {"1": 1, "true": 1, "yes": 1, "y": 1, "duplicate": 1,
               "0": 0, "false": 0, "no": 0, "n": 0, "not_duplicate": 0}
    return series.astype(str).str.strip().str.lower().map(mapping)


def clean_questions(df: pd.DataFrame) -> tuple[pd.DataFrame, dict, list[str]]:
    warnings: list[str] = []
    report = {"rows_read": len(df)}
    df = _rename_with_aliases(df)
    if "question_title" not in df.columns and "question_body" not in df.columns:
        raise DatasetError(
            "No question text column found. Expected a column named question_title "
            "(or title / question) or question_body. Found: " + ", ".join(map(str, df.columns)))
    for col in ("question_id", "question_title", "question_body", "answer", "source_url"):
        if col not in df.columns:
            df[col] = ""
        df[col] = _clean_text(df[col]) if col != "question_id" else df[col].fillna("").astype(str).str.strip()
    if "is_duplicate" in df.columns:
        df["is_duplicate"] = _to_flag(df["is_duplicate"])
    else:
        df["is_duplicate"] = np.nan
    if "group_id" not in df.columns:
        df["group_id"] = ""
    df["group_id"] = df["group_id"].fillna("").astype(str).str.strip()

    # Missing titles: fall back to the start of the body; drop rows with neither.
    no_title = df["question_title"] == ""
    fallback = df["question_body"].str.slice(0, 120)
    df.loc[no_title, "question_title"] = fallback[no_title]
    empty = df["question_title"] == ""
    if empty.any():
        warnings.append(f"{int(empty.sum())} row(s) without any question text were dropped.")
    report["dropped_no_text"] = int(empty.sum())
    df = df[~empty]

    # Only keep safe http(s) links (blocks e.g. javascript: URLs).
    bad_url = (df["source_url"] != "") & ~df["source_url"].str.match(r"^https?://", case=False)
    if bad_url.any():
        warnings.append(f"{int(bad_url.sum())} invalid source URL(s) were ignored.")
    df.loc[bad_url, "source_url"] = ""

    df["has_answer"] = df["answer"] != ""
    # Duplicate records: same normalised text. Prefer the copy that has an answer.
    key = (df["question_title"] + " " + df["question_body"]).str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
    df = df.assign(_key=key).sort_values("has_answer", ascending=False, kind="stable")
    before = len(df)
    df = df.drop_duplicates("_key").sort_index().drop(columns="_key")
    report["dropped_duplicate_records"] = before - len(df)
    if before - len(df):
        warnings.append(f"{before - len(df)} duplicate record(s) (identical text) were removed.")

    # Ensure unique, non-empty ids.
    df = df.reset_index(drop=True)
    auto = pd.Series([f"q{i + 1}" for i in range(len(df))], index=df.index)
    ids = df["question_id"].where(df["question_id"] != "", auto)
    if ids.duplicated().any():
        warnings.append("Duplicate question_id values were found; ids were made unique.")
        nth = ids.groupby(ids).cumcount()
        ids = ids.where(nth == 0, ids + "_" + nth.astype(str))
    df["question_id"] = ids
    df["search_text"] = (df["question_title"] + " " + df["question_body"]).str.strip()

    if len(df) == 0:
        raise DatasetError("No usable rows remained after cleaning.")
    report.update(rows_final=len(df), answered=int(df["has_answer"].sum()),
                  with_url=int((df["source_url"] != "").sum()))
    if report["answered"] == 0:
        warnings.append("No row contains an answer: similar-question search and duplicate "
                        "detection work, but answer recommendation is unavailable.")
    cols = config.SCHEMA_COLUMNS + ["group_id", "has_answer", "search_text"]
    return df[cols + [c for c in df.columns if c not in cols]], report, warnings


def clean_pairs(df: pd.DataFrame) -> tuple[pd.DataFrame, dict, list[str]]:
    warnings: list[str] = []
    df = df.copy()
    df.columns = [_norm(c) for c in df.columns]
    label_col = next((c for c in PAIR_LABELS if c in df.columns), None)
    if label_col is None or "question1" not in df.columns or "question2" not in df.columns:
        raise DatasetError("Pair files need the columns question1, question2 and is_duplicate (or label).")
    out = pd.DataFrame({
        "question1": _clean_text(df["question1"]), "question2": _clean_text(df["question2"]),
        "is_duplicate": _to_flag(df[label_col]),
    })
    for extra in ("qid1", "qid2"):
        if extra in df.columns:
            out[extra] = df[extra].astype(str).str.strip()
    n0 = len(out)
    out = out[(out.question1 != "") & (out.question2 != "") & out.is_duplicate.notna()]
    if n0 - len(out):
        warnings.append(f"{n0 - len(out)} pair(s) with missing text or label were dropped.")
    out["is_duplicate"] = out["is_duplicate"].astype(int)
    n1 = len(out)
    out = out.drop_duplicates(["question1", "question2"]).reset_index(drop=True)
    if n1 - len(out):
        warnings.append(f"{n1 - len(out)} repeated pair(s) were removed.")
    if out.is_duplicate.nunique() < 2:
        warnings.append("The pairs contain only one class; evaluation needs both duplicates and non-duplicates.")
    report = {"rows_read": n0, "pairs_final": len(out), "duplicate_pairs": int(out.is_duplicate.sum())}
    if len(out) == 0:
        raise DatasetError("No usable labelled pairs remained after cleaning.")
    return out, report, warnings


def pairs_to_corpus(pairs: pd.DataFrame) -> pd.DataFrame:
    """Unique questions from a pair table (no answers: used for similarity/duplicate search)."""
    rows, seen = [], set()
    has_ids = {"qid1", "qid2"} <= set(pairs.columns)
    for _, r in pairs.iterrows():
        for side in ("1", "2"):
            text = r["question" + side]
            k = text.lower()
            if k in seen:
                continue
            seen.add(k)
            qid = r["qid" + side] if has_ids else f"p{len(rows) + 1}"
            rows.append({"question_id": qid, "question_title": text, "question_body": "",
                         "answer": "", "source_url": "", "is_duplicate": np.nan})
    return clean_questions(pd.DataFrame(rows))[0]


def pairs_from_groups(df: pd.DataFrame, neg_ratio: int = 3, seed: int = config.RANDOM_SEED) -> pd.DataFrame | None:
    """Build labelled pairs from a `group_id` column (same group = duplicate)."""
    if "group_id" not in df.columns or (df["group_id"] != "").sum() < 4:
        return None
    gid = [g if g else f"__single_{i}" for i, g in enumerate(df["group_id"])]
    titles = df["question_title"].tolist()
    n = len(titles)
    pos, neg_pool = [], []
    for i in range(n):
        for j in range(i + 1, n):
            (pos if gid[i] == gid[j] else neg_pool).append((i, j))
    if not pos:
        return None
    rng = np.random.default_rng(seed)
    take = min(len(neg_pool), neg_ratio * len(pos))
    neg = [neg_pool[k] for k in rng.choice(len(neg_pool), size=take, replace=False)]
    rows = [(titles[i], titles[j], 1) for i, j in pos] + [(titles[i], titles[j], 0) for i, j in neg]
    out = pd.DataFrame(rows, columns=["question1", "question2", "is_duplicate"])
    return out.sample(frac=1, random_state=seed).reset_index(drop=True)


# ------------------------------------------------------------------ public API
def load_dataset(source, max_rows: int | None = config.MAX_INDEX_ROWS,
                 seed: int = config.RANDOM_SEED, build_corpus: bool = True) -> LoadResult:
    """`max_rows` caps the number of QUESTIONS indexed for search. `build_corpus=False`
    skips building the search corpus of a pair file (used by the evaluation CLI)."""
    df, warnings, n_bad, name = _read_table(source)
    cols = {_norm(c) for c in df.columns}
    is_pairs = {"question1", "question2"} <= cols and any(c in cols for c in PAIR_LABELS)
    if is_pairs:
        pairs, report, w = clean_pairs(df)
        warnings += w
        report["malformed_rows_skipped"] = n_bad
        if not build_corpus:
            empty = pd.DataFrame(columns=config.SCHEMA_COLUMNS + ["group_id", "has_answer", "search_text"])
            report.update(rows_final=0, answered=0)
            return LoadResult("pairs", empty, pairs, warnings, report, name)
        corpus_src = pairs
        if max_rows and len(pairs) * 2 > max_rows:      # each pair contributes up to 2 questions
            corpus_src = pairs.sample(max_rows // 2, random_state=seed).reset_index(drop=True)
            warnings.append(f"Only about {max_rows:,} questions (from {max_rows // 2:,} random pairs) were used to "
                            "build the search index, to keep indexing fast. The full file is still used for evaluation.")
        questions = pairs_to_corpus(corpus_src)
        warnings.append("This is a question-PAIR file: it has no answers, so answer recommendation "
                        "is unavailable. Similar-question search, duplicate detection and evaluation work.")
        report.update(rows_final=len(questions), answered=0)
        return LoadResult("pairs", questions, pairs, warnings, report, name)

    questions, report, w = clean_questions(df)
    warnings += w
    report["malformed_rows_skipped"] = n_bad
    if max_rows and len(questions) > max_rows:
        questions = questions.sample(max_rows, random_state=seed).sort_index().reset_index(drop=True)
        warnings.append(f"Dataset truncated to a random sample of {max_rows:,} rows for indexing.")
        report.update(rows_final=len(questions), answered=int(questions.has_answer.sum()))
    return LoadResult("questions", questions, pairs_from_groups(questions), warnings, report, name)


def load_sample() -> LoadResult:
    if not config.SAMPLE_QUESTIONS_PATH.exists():
        raise DatasetError("data/sample_questions.csv is missing. Recreate it with: "
                           "python scripts/make_sample_data.py")
    res = load_dataset(config.SAMPLE_QUESTIONS_PATH)
    res.is_sample = True
    res.source_name = "sample_questions.csv (SAMPLE DATA)"
    return res


def dataset_stats(df: pd.DataFrame) -> dict:
    return {
        "questions": len(df),
        "answered": int(df["has_answer"].sum()),
        "unanswered": int((~df["has_answer"]).sum()),
        "with_source_url": int((df["source_url"] != "").sum()),
        "marked_duplicates": int((df["is_duplicate"] == 1).sum()),
    }
