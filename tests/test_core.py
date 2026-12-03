"""Core tests. Run:  python -m tests.test_core   (or: python -m pytest tests)"""
from __future__ import annotations

import io
import os
import subprocess
import sys
import tempfile
import types
import zlib
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evaluation.evaluate import evaluate_classification, split_pairs, unique_questions
from evaluation.metrics import (best_threshold, classification_metrics, hit_at_k, precision_at_k,
                                recall_at_k, reciprocal_rank)
from evaluation.model_comparison import run_comparison, save_results, summary_table
from nlp.clustering import cluster_questions
from nlp.embedding_model import EmbeddingModel
from nlp.preprocessing import Preprocessor, _rule_lemma, get_preprocessor
from services.dataset_loader import DatasetError, load_dataset, load_sample
from services.recommendation_service import RecommendationService
from services.search_service import SearchService


def _named(text: str, name: str = "data.csv") -> io.BytesIO:
    f = io.BytesIO(text.encode("utf-8"))
    f.name = name
    return f


@contextmanager
def fake_sentence_transformers():
    """Injects a deterministic hashing 'model' so the embedding code path can be tested offline."""
    class FakeModel:
        def __init__(self, name): self.name = name
        def encode(self, texts, batch_size=64, convert_to_numpy=True, normalize_embeddings=True,
                   show_progress_bar=False):
            out = np.zeros((len(texts), 64), dtype=np.float32)
            for i, t in enumerate(texts):
                for tok in t.lower().split():
                    out[i, zlib.crc32(tok.encode()) % 64] += 1
            n = np.linalg.norm(out, axis=1, keepdims=True)
            return out / np.where(n == 0, 1, n)
    mod = types.ModuleType("sentence_transformers")
    mod.SentenceTransformer = FakeModel
    old = sys.modules.get("sentence_transformers")
    sys.modules["sentence_transformers"] = mod
    try:
        yield
    finally:
        if old is None:
            sys.modules.pop("sentence_transformers", None)
        else:
            sys.modules["sentence_transformers"] = old


SAMPLE = load_sample()
SERVICE = SearchService(SAMPLE.questions, EmbeddingModel(model_name="definitely/not-a-real-model"))


# ------------------------------------------------------------------ preprocessing
def test_preprocessing_keeps_negations_and_question_words():
    s = get_preprocessor().steps("Why can't I NOT use https://x.com/a?b=1 in C++ loops?")
    assert "not" in s["tokens_no_stopwords"] and "why" in s["tokens_no_stopwords"]
    assert "c++" in s["tokens"]
    assert "https" not in s["tokens"] and "x" not in s["tokens"]
    assert s["lemmas"][-1] == "loop"


def test_rule_lemmatizer():
    assert {_rule_lemma(w) for w in ("rendering", "renders", "rendered")} == {"render"}
    assert _rule_lemma("copied") == "copy" and _rule_lemma("process") == "process"


def test_same_preprocessing_for_index_and_query():
    text = SERVICE.texts[0]            # indexed text = title + body
    top = SERVICE.search(text, "tfidf", 1).results[0]
    assert top.index == 0 and top.score > 0.999


def test_nltk_backend_with_fake_nltk():
    nltk = types.ModuleType("nltk"); nltk.download = lambda *a, **k: True
    corpus = types.ModuleType("nltk.corpus")
    corpus.stopwords = types.SimpleNamespace(words=lambda lang: ["the", "a", "not", "how", "is"])
    stem = types.ModuleType("nltk.stem")
    class WNL:
        def lemmatize(self, w, pos="n"): return w[:-1] if w.endswith("s") and len(w) > 3 else w
    stem.WordNetLemmatizer = WNL
    saved = {k: sys.modules.get(k) for k in ("nltk", "nltk.corpus", "nltk.stem")}
    sys.modules.update({"nltk": nltk, "nltk.corpus": corpus, "nltk.stem": stem})
    try:
        pre = Preprocessor()
        assert "NLTK" in pre.backend and "fallback" not in pre.backend
        assert pre("How is the cats not running") == "how cat not running"
    finally:
        for k, v in saved.items():
            if v is None: sys.modules.pop(k, None)
            else: sys.modules[k] = v


# ------------------------------------------------------------------ search / recommendation
def test_tfidf_finds_paraphrase():
    out = SERVICE.search("Why is React rendering my component more than once?", "tfidf", 3)
    groups = {SERVICE.df.loc[r.index, "group_id"] for r in out.results[:2]}
    assert "react_render" in groups


def test_recommend_only_answered():
    rec = RecommendationService(SERVICE).recommend("flip a string backwards in python", "tfidf", 5)
    assert rec.output.results and all(r.has_answer and r.answer for r in rec.output.results)


def test_recommend_when_no_answers():
    pairs = pd.DataFrame({"question1": ["a b c d"] * 20, "question2": [f"x{i} y z" for i in range(20)],
                          "is_duplicate": [i % 2 for i in range(20)]})
    res = load_dataset(_named(pairs.to_csv(index=False)))
    svc = SearchService(res.questions)
    rec = RecommendationService(svc).recommend("a b c", "tfidf", 3)
    assert rec.output.results == [] and "no answers" in rec.message


def test_duplicate_threshold_and_disclaimer():
    q = "How can I reverse a string in Python?"
    assert SERVICE.detect_duplicates(q, "tfidf", 0.3).is_potential_duplicate
    rep = SERVICE.detect_duplicates("How to bake sourdough bread at home", "tfidf", 0.5)
    assert not rep.is_potential_duplicate and "does not guarantee" in rep.disclaimer


def test_invalid_queries():
    for bad in ("", "   ", None):
        try:
            SERVICE.search(bad, "tfidf"); assert False
        except ValueError:
            pass
    try:
        SERVICE.search("the of and to", "tfidf"); assert False
    except ValueError as exc:
        assert "meaningful" in str(exc)


def test_embedding_fallback_to_tfidf_when_unavailable():
    out = SERVICE.search("reverse a string", "embeddings", 3)
    assert out.method_used == "tfidf" and out.note and out.results


def test_embedding_path_with_fake_model():
    with fake_sentence_transformers(), tempfile.TemporaryDirectory() as tmp:
        emb = EmbeddingModel(cache_dir=tmp)
        svc = SearchService(SAMPLE.questions, emb)
        out = svc.search("reverse a string in python", "embeddings", 3)
        assert out.method_used == "embeddings" and out.note is None and len(out.results) == 3
        assert len(list(Path(tmp).glob("emb_*.npy"))) == 1            # corpus vectors cached on disk
        v = emb.encode(["hello world"]); assert abs(np.linalg.norm(v[0]) - 1) < 1e-5
        res = run_comparison(SAMPLE.pairs, ("tfidf", "embeddings"), emb)
        assert set(res["models"]) == {"tfidf", "embeddings"} and not res["skipped"]


# ------------------------------------------------------------------ dataset loader
def test_loader_cleaning():
    csv_text = (
        "Title,Body,Answer,URL\n"
        "How to A?,body a,Do A,https://example.com/a\n"
        "How to A?,body a,,\n"                                  # duplicate record, no answer
        ",,orphan answer,\n"                                    # no text -> dropped
        "How to B?,,N/A,javascript:alert(1)\n"                  # null answer, unsafe url
        "How to C?,<p>html &amp; body</p>,<b>Do C</b>,http://example.com/c\n"
        "bad,row,with,too,many,fields,here\n"                   # malformed
    )
    res = load_dataset(_named(csv_text))
    df = res.questions
    assert res.kind == "questions" and len(df) == 3
    assert df.loc[df.question_title == "How to A?", "has_answer"].iloc[0]       # answered copy kept
    b = df[df.question_title == "How to B?"].iloc[0]
    assert not b.has_answer and b.source_url == ""
    c = df[df.question_title == "How to C?"].iloc[0]
    assert c.question_body == "html & body" and c.answer == "Do C"
    assert res.report["malformed_rows_skipped"] == 1
    assert any("duplicate record" in w for w in res.warnings)


def test_loader_errors():
    for text, msg in (("", "empty"), ("foo,bar\n1,2\n", "No question text column")):
        try:
            load_dataset(_named(text)); assert False
        except DatasetError as exc:
            assert msg in str(exc)


def test_loader_pairs_glue_label_and_latin1():
    text = "idx,question1,question2,label\n" + "\n".join(
        f"{i},What is q{i} é?,What is r{i}?,{i % 2}" for i in range(12))
    f = io.BytesIO(text.encode("latin-1")); f.name = "qqp.tsv.csv"
    res = load_dataset(f)
    assert res.kind == "pairs" and len(res.pairs) == 12 and res.report["answered"] == 0
    assert set(res.pairs.is_duplicate) == {0, 1} and any("latin-1" in w for w in res.warnings)


def test_sample_dataset_properties():
    assert SAMPLE.is_sample and SAMPLE.report["rows_final"] == 50
    assert SAMPLE.questions.source_url.eq("").all()            # no fabricated links
    assert SAMPLE.pairs is not None and SAMPLE.pairs.is_duplicate.nunique() == 2


# ------------------------------------------------------------------ metrics / evaluation
def test_metrics_known_values():
    m = classification_metrics([1, 1, 0, 0], [1, 0, 1, 0])
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (1, 1, 1, 1)
    assert m["precision"] == m["recall"] == m["f1"] == 0.5
    ranked, rel = [5, 2, 9], {2, 9}
    assert precision_at_k(ranked, rel, 2) == 0.5 and recall_at_k(ranked, rel, 2) == 0.5
    assert reciprocal_rank(ranked, rel) == 0.5 and hit_at_k(ranked, rel, 1) == 0.0
    t, f1, _ = best_threshold([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
    assert f1 == 1.0 and 0.2 < t <= 0.8


def test_split_is_disjoint():
    tr, va, te = split_pairs(SAMPLE.pairs)
    key = lambda d: set(zip(d.question1, d.question2))
    assert not (key(tr) & key(va)) and not (key(tr) & key(te)) and not (key(va) & key(te))
    assert len(tr) + len(va) + len(te) == len(SAMPLE.pairs)


def test_threshold_is_tuned_on_validation_only():
    splits = split_pairs(SAMPLE.pairs)
    base = evaluate_classification("tfidf", splits)
    tr, va, te = splits
    flipped = te.copy(); flipped["is_duplicate"] = 1 - flipped["is_duplicate"]
    other = evaluate_classification("tfidf", (tr, va, flipped))
    assert base["threshold"] == other["threshold"]               # test labels cannot influence it
    assert base["f1"] != other["f1"] or base["accuracy"] != other["accuracy"]


def test_comparison_outputs_and_files():
    res = run_comparison(SAMPLE.pairs, ("tfidf",))
    tbl = summary_table(res)
    assert len(tbl) == 1 and 0 <= tbl.loc[0, "F1"] <= 1 and "MRR" in tbl
    with tempfile.TemporaryDirectory() as tmp:
        save_results(res, tmp)
        names = {p.name for p in Path(tmp).iterdir()}
        assert {"comparison_results.json", "comparison_summary.csv", "metrics.png", "confusion_matrix.png",
                "threshold_selection.png", "retrieval_at_k.png", "latency.png"} <= names


def test_clustering():
    matrix, used, _ = SERVICE.get_matrix("tfidf")
    clusters = cluster_questions(matrix, SERVICE.texts, 8)
    assert sum(c.size for c in clusters) == len(SERVICE.texts)
    assert all(c.representative in c.members for c in clusters)


def test_stackexchange_converter():
    xml = ('<posts><row Id="1" PostTypeId="1" AcceptedAnswerId="2" Title="How to X?" Body="&lt;p&gt;Body&lt;/p&gt;"/>'
           '<row Id="2" PostTypeId="2" ParentId="1" Body="&lt;p&gt;Do X&lt;/p&gt;"/>'
           '<row Id="3" PostTypeId="1" Title="No accepted answer" Body="b"/></posts>')
    with tempfile.TemporaryDirectory() as tmp:
        src, out = Path(tmp, "Posts.xml"), Path(tmp, "out.csv")
        src.write_text(xml, encoding="utf-8")
        subprocess.run([sys.executable, str(ROOT / "scripts/convert_stackexchange.py"), str(src),
                        "--site", "ai.stackexchange.com", "-o", str(out)], check=True, capture_output=True)
        df = pd.read_csv(out, dtype=str, keep_default_na=False)
        assert len(df) == 1 and df.answer[0] == "Do X" and df.source_url[0].endswith("/questions/1")
        assert len(load_dataset(out).questions) == 1


if __name__ == "__main__":
    failed = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn(); print(f"PASS  {name}")
            except Exception as exc:
                failed += 1; print(f"FAIL  {name}: {type(exc).__name__}: {exc}")
    print(f"\n{'ALL TESTS PASSED' if not failed else str(failed) + ' TEST(S) FAILED'}")
    sys.exit(1 if failed else 0)
