"""Text preprocessing.

Pipeline: strip HTML -> lowercase -> URL removal -> contraction expansion ->
punctuation removal -> tokenization -> stop-word removal -> lemmatization.

Negations (not, never, no ...) and question words (how, why, what ...) are
deliberately KEPT because they change the meaning of a question.

NLTK (stop-words + WordNet lemmatizer) is used when available. If NLTK or its
data cannot be loaded (e.g. offline), a built-in stop-word list and a small
rule-based lemmatizer are used instead, so the project always runs.
The same Preprocessor is applied to indexed questions and to user queries.
"""
from __future__ import annotations

import html
import re
from functools import lru_cache

URL_RE = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)
HTML_TAG_RE = re.compile(r"<[^>]+>")
TOKEN_RE = re.compile(r"c\+\+|c#|f#|[a-z0-9]+")   # keeps c++, c#, f# intact
WS_RE = re.compile(r"\s+")

NEGATIONS = frozenset({"no", "not", "nor", "never", "none", "nothing", "nobody",
                       "neither", "without", "cannot"})
QUESTION_WORDS = frozenset({"how", "why", "what", "when", "where", "which", "who", "whom"})
PRESERVED = NEGATIONS | QUESTION_WORDS

_CONTRACTIONS = [
    (re.compile(r"\bwon't\b"), "will not"), (re.compile(r"\bcan't\b"), "can not"),
    (re.compile(r"\bshan't\b"), "shall not"), (re.compile(r"n't\b"), " not"),
    (re.compile(r"'re\b"), " are"), (re.compile(r"'m\b"), " am"),
    (re.compile(r"'ve\b"), " have"), (re.compile(r"'ll\b"), " will"),
    (re.compile(r"'d\b"), " would"),
]

_FALLBACK_STOPWORDS = frozenset((
    "i me my myself we our ours ourselves you your yours yourself yourselves he him his "
    "himself she her hers herself it its itself they them their theirs themselves what "
    "which who whom this that these those am is are was were be been being have has had "
    "having do does did doing a an the and but if or because as until while of at by for "
    "with about against between into through during before after above below to from up "
    "down in out on off over under again further then once here there when where why how "
    "all any both each few more most other some such no nor not only own same so than too "
    "very s t can will just should now d ll m o re ve y"
).split())


def strip_html(text: str) -> str:
    if "<" in text or "&" in text:
        text = html.unescape(HTML_TAG_RE.sub(" ", text))
    return text


def light_clean(text: object) -> str:
    """Minimal cleaning for sentence-embedding input (keeps case, punctuation, stop-words)."""
    text = "" if text is None else str(text)
    text = URL_RE.sub(" ", strip_html(text))
    return WS_RE.sub(" ", text).strip()


# Words ending in -ing / -ed / -s that are NOT inflections (the fallback must not mangle them).
_KEEP = frozenset(("something anything nothing everything morning evening during spring string sibling "
                   "building wedding ceiling feeling meaning clothing painting darling business class glass "
                   "kindness happiness sadness illness news series species always perhaps sometimes "
                   "hundred thousand sacred bed red need speed breed seed weed").split())


_IE_NOUNS = frozenset("movies cookies zombies calories selfies hippies rookies brownies smoothies veggies "
                      "newbies genies aussies commies indies".split())


def _rule_lemma(w: str) -> str:
    """Tiny suffix-stripping lemmatizer used only when WordNet is unavailable."""
    if len(w) <= 3 or w.isdigit() or w in _KEEP:
        return w
    if w.endswith("sses"):
        return w[:-2]
    if w.endswith(("xes", "ches", "shes", "zes")):
        return w[:-2]
    if w in _IE_NOUNS:
        return w[:-1]
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith("ied") and len(w) > 4:
        return w[:-3] + "y"
    for suffix, min_len in (("ing", 6), ("ed", 5)):
        if w.endswith(suffix) and len(w) >= min_len:
            stem = w[: -len(suffix)]
            if len(stem) >= 3 and stem[-1] == stem[-2] and stem[-1] not in "lsz":
                stem = stem[:-1]
            return stem
    if w.endswith("s") and not w.endswith(("ss", "us", "is")):
        return w[:-1]
    return w


class Preprocessor:
    def __init__(self, remove_stopwords: bool = True, lemmatize: bool = True,
                 use_nltk: bool = True):
        self.remove_stopwords = remove_stopwords
        self.lemmatize = lemmatize
        self._lemma = lru_cache(maxsize=1_000_000)(self._lemma_uncached)   # vocabulary is small
        self._wn = self._init_wordnet() if (lemmatize and use_nltk) else None
        nltk_stop = self._init_stopwords() if use_nltk else None
        self.stopwords = frozenset((nltk_stop or _FALLBACK_STOPWORDS) - PRESERVED)
        self.backend = (
            f"stop-words: {'NLTK' if nltk_stop else 'built-in list'}; "
            f"lemmatizer: {'NLTK WordNet' if self._wn else 'rule-based fallback'}"
        )

    # ------------------------------------------------------------- backends
    @staticmethod
    def _init_stopwords():
        try:
            from nltk.corpus import stopwords
        except Exception:
            return None
        for attempt in range(2):
            try:
                return frozenset(stopwords.words("english"))
            except LookupError:
                if attempt == 0:
                    try:
                        import nltk
                        nltk.download("stopwords", quiet=True)
                    except Exception:
                        return None
            except Exception:
                return None
        return None

    @staticmethod
    def _init_wordnet():
        try:
            from nltk.stem import WordNetLemmatizer
            wn = WordNetLemmatizer()
        except Exception:
            return None
        for attempt in range(2):
            try:
                wn.lemmatize("tests")
                return wn
            except LookupError:
                if attempt == 0:
                    try:
                        import nltk
                        nltk.download("wordnet", quiet=True)
                        nltk.download("omw-1.4", quiet=True)
                    except Exception:
                        return None
            except Exception:
                return None
        return None

    # ------------------------------------------------------------- pipeline
    def _lemma_uncached(self, tok: str) -> str:
        if tok.isdigit() or len(tok) <= 3:
            return tok
        if self._wn is not None:
            return self._wn.lemmatize(self._wn.lemmatize(tok, "v"), "n")
        return _rule_lemma(tok)

    def _keep(self, tok: str) -> bool:
        if self.remove_stopwords and tok in self.stopwords:
            return False
        return len(tok) > 1 or tok.isdigit() or tok in {"c", "r"}

    def steps(self, text: object) -> dict:
        """Return the output of every stage (used by the NLP Pipeline page)."""
        raw = "" if text is None else str(text)
        stripped = strip_html(raw)
        lowered = stripped.replace("\u2019", "'").lower()
        no_url = URL_RE.sub(" ", lowered)
        expanded = no_url
        for pattern, repl in _CONTRACTIONS:
            expanded = pattern.sub(repl, expanded)
        no_punct = WS_RE.sub(" ", re.sub(r"[^a-z0-9\s+#]", " ", expanded)).strip()
        tokens = TOKEN_RE.findall(no_punct)
        kept = [t for t in tokens if self._keep(t)]
        removed = [t for t in tokens if not self._keep(t)]
        lemmas = [self._lemma(t) for t in kept] if self.lemmatize else kept
        return {
            "raw": raw, "lowercased": lowered, "url_removed": WS_RE.sub(" ", no_url).strip(),
            "punctuation_removed": no_punct, "tokens": tokens,
            "tokens_no_stopwords": kept, "removed_stopwords": removed,
            "lemmas": lemmas, "final": " ".join(lemmas),
        }

    def __call__(self, text: object) -> str:
        return self.steps(text)["final"]


@lru_cache(maxsize=1)
def get_preprocessor() -> Preprocessor:
    return Preprocessor()


def preprocess(text: object) -> str:
    return get_preprocessor()(text)
