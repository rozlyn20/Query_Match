"""UI smoke test WITHOUT Streamlit: every page and interaction runs against a stub `streamlit` module.

Catches plumbing errors (wrong names/arguments, exceptions in page logic, missing HTML pieces).
It does NOT verify real browser rendering: run `streamlit run app.py` for that.
Run:  python -m tests.smoke_ui
"""
from __future__ import annotations

import io
import runpy
import sys
import tempfile
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tests.fixtures import build_db  # noqa: E402
from tests.test_core import fake_sentence_transformers  # noqa: E402
from utils import config  # noqa: E402


class Rerun(Exception):
    pass


WIDGETS = {"radio", "selectbox", "select_slider", "text_input", "slider", "number_input", "checkbox", "toggle",
           "form_submit_button", "button", "file_uploader"}


class Dummy:
    """Stands in for containers/columns/tabs; widget calls on them are forwarded (as in real Streamlit)."""
    def __init__(self, calls, owner=None): self._calls, self._owner = calls, owner
    def __enter__(self): return self
    def __exit__(self, *a): return False
    def __getattr__(self, name):
        if self._owner is not None and name in WIDGETS:
            return getattr(self._owner, name)
        def f(*a, **k):
            self._calls.append((name, a, k)); return Dummy(self._calls, self._owner)
        return f


class FakeStreamlit(types.ModuleType):
    def __init__(self, responses):
        super().__init__("streamlit")
        self.responses, self.calls, self.session_state = responses, [], {}
        self.query_params, self.sidebar = {}, Dummy(self.calls, self)

    def __getattr__(self, name):
        def f(*a, **k):
            self.calls.append((name, a, k)); return Dummy(self.calls, self)
        return f

    def _val(self, key, default):
        if key in self.responses: v = self.responses[key]
        elif key in self.session_state: v = self.session_state[key]
        else: v = default
        if key: self.session_state[key] = v
        return v

    def cache_resource(self, *a, **k): return a[0] if a and callable(a[0]) else (lambda fn: fn)
    cache_data = cache_resource
    def stop(self): raise SystemExit("st.stop()")
    def rerun(self): raise Rerun()
    def columns(self, spec, **k): return [Dummy(self.calls, self) for _ in range(spec if isinstance(spec, int) else len(spec))]
    def tabs(self, labels): return [Dummy(self.calls, self) for _ in labels]
    def radio(self, label, options, index=0, **k): return self._val(k.get("key"), list(options)[index])
    def selectbox(self, label, options, index=0, **k): return self._val(k.get("key"), list(options)[index])
    def select_slider(self, label, options, value=None, **k): return self._val(k.get("key"), value if value is not None else list(options)[0])
    def text_input(self, label, **k): return self._val(k.get("key"), k.get("value", ""))
    def slider(self, label, *a, **k): return self._val(k.get("key"), k.get("value", a[2] if len(a) > 2 else a[0]))
    def number_input(self, label, *a, **k): return self._val(k.get("key"), a[2] if len(a) > 2 else 0)
    def checkbox(self, label, **k): return self._val(k.get("key"), k.get("value", False))
    def toggle(self, label, **k): return self._val(k.get("key"), k.get("value", False))
    def file_uploader(self, label, **k): return self.responses.get(k.get("key"))
    def form_submit_button(self, label, **k): return bool(self.responses.get(label, False))
    def button(self, label, **k):
        clicked = bool(self.responses.get(k.get("key") or label, False)) and not k.get("disabled")
        if clicked and k.get("on_click"): k["on_click"](*k.get("args", ()))
        return clicked


def run(responses, fake_embeddings=False, reddit_db=None):
    for m in [m for m in sys.modules if m == "app" or m.startswith("ui")]:
        del sys.modules[m]
    st = FakeStreamlit(responses)
    sys.modules["streamlit"] = st
    ctx = fake_sentence_transformers() if fake_embeddings else None
    if ctx: ctx.__enter__()
    try:
        runpy.run_path(str(ROOT / "app.py"), run_name="__main__")
    except Rerun:
        pass
    finally:
        if ctx: ctx.__exit__(None, None, None)
    return st


def htmls(st): return " ".join(a[0] for n, a, k in st.calls if n == "markdown" and a and isinstance(a[0], str))
def count(st, name): return sum(1 for n, *_ in st.calls if n == name)


def upload(text, name):
    f = io.BytesIO(text.encode()); f.size = len(text); f.name = name
    return f


def main() -> int:
    tmp = tempfile.TemporaryDirectory()
    db = build_db(Path(tmp.name) / "raw")
    config.REDDIT_DB_PATH, config.REDDIT_INDEX_DIR, config.CACHE_DIR = db, Path(tmp.name) / "index", Path(tmp.name) / "cache"
    q = {"s_input": "what movie scene made you cry", "Search": True, "mode_s": "tfidf"}
    # (label, responses, must_contain_in_html, expected_error_count, fake_embeddings)
    reddit = [
        ("landing", {"nav_page": "Search"}, ["Find the answer", "Popular right now", "qm-how"], 0, False),
        ("search keyword", q, ["qm-best", "qm-verdict", "qm-q-title", "Show 2 more answers", "questions searched"], 0, False),
        ("search filters", {**q, "s_votes": 1000, "s_ans": True, "s_years": (2020, 2025)}, ["qm-q-title"], 0, False),
        ("search no results", {**q, "s_input": "zzzz qqqq xxxx", "s_votes": 10000}, ["No matching questions"], 0, False),
        ("search stopwords only", {**q, "s_input": "the of and"}, [], 1, False),
        ("search empty submit", {"s_input": "  ", "Search": True}, ["Find the answer"], 0, False),
        ("semantic unavailable", {**q, "mode_s": "embeddings"}, ["Find the answer"], 0, False),
        ("semantic not built", {**q, "mode_s": "embeddings"}, ["semantic index has not been built"], 0, True),
        ("semantic build", {**q, "mode_s": "embeddings", "build_semantic": True}, [], 0, True),
        ("check keyword", {"nav_page": "Check a question", "c_input": "what is the movie scene that made you cry", "Check question": True,
                           "mode_c": "tfidf"}, ["qm-verdict", "Closest existing questions"], 0, False),
        ("check new question", {"nav_page": "Check a question", "c_input": "how do volcanoes form lava", "Check question": True,
                                "mode_c": "tfidf", "c_thr_tfidf": 0.9}, ["No close duplicate", "qm-cta"], 0, False),
        ("explore", {"nav_page": "Explore"}, ["Explore", "qm-q-title", "Page 1 of"], 0, False),
        ("explore next page", {"nav_page": "Explore", "ex_next": True}, ["qm-q-title"], 0, False),
        ("insights", {"nav_page": "Insights", "cmp_run": True, "cmp_emb": False}, ["Insights", "qm-stat"], 0, False),
        ("data (reddit)", {"nav_page": "Data"}, ["Search indexes", "Questions per year"], 0, False),
        ("data upload+use", {"nav_page": "Data", "ds_use": True, "ds_upload": upload(
            "title,body,answer,url\nHow do I install numpy?,,Use pip install numpy,https://example.com/1\n"
            "What is a decorator?,python,A function that wraps another function,https://example.com/2\nHow to sort a list?,,Use sorted(),\n", "mine.csv")},
         ["Search indexes"], 0, False),
        ("data bad upload", {"nav_page": "Data", "ds_upload": upload("foo,bar\n1,2\n", "bad.csv")}, ["Search indexes"], 1, False),
    ]
    failed = 0

    def check(label, resp, needles, errors, fake):
        nonlocal failed
        try:
            st = run(resp, fake)
            h = htmls(st)
            missing = [n for n in needles if n not in h]
            assert not missing, f"missing in rendered HTML: {missing}"
            assert count(st, "error") == errors, f"expected {errors} st.error calls, got {count(st, 'error')}"
            assert "<script" not in h
            print(f"PASS  {label:24s} html={len(h):6d} chars  warnings={count(st, 'warning')}")
        except Exception as exc:
            import traceback; traceback.print_exc()
            failed += 1; print(f"FAIL  {label}: {type(exc).__name__}: {exc}")

    for row in reddit:
        check(*row)
    # no AskReddit database -> sample workspace + onboarding card
    config.REDDIT_DB_PATH = Path(tmp.name) / "missing.sqlite"
    check("no db: search (sample)", {"s_input": "reverse a string", "Search": True, "mode_s": "tfidf"}, ["qm-best"], 0, False)
    check("no db: data onboarding", {"nav_page": "Data"}, ["Add the AskReddit dataset", "Sample data"], 0, False)
    check("no db: explore", {"nav_page": "Explore"}, ["Explore needs the AskReddit workspace"], 0, False)
    print("\nALL UI SMOKE TESTS PASSED" if not failed else f"\n{failed} FAILED")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
