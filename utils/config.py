"""Central configuration for QueryMatch."""
from __future__ import annotations

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
CACHE_DIR = DATA_DIR / "cache"          # cached sentence embeddings (.npy)
RESULTS_DIR = ROOT_DIR / "results"      # evaluation outputs (json/csv/png)
ASSETS_DIR = ROOT_DIR / "assets"
SAMPLE_QUESTIONS_PATH = DATA_DIR / "sample_questions.csv"

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

# Method key -> display name (keys are used everywhere in code)
METHODS = {
    "tfidf": "TF-IDF + Cosine",
    "embeddings": "Sentence Embeddings (MiniLM) + Cosine",
}
# Starting points only. Tune on a validation split (see Model Comparison page).
DEFAULT_THRESHOLDS = {"tfidf": 0.50, "embeddings": 0.70}

DEFAULT_TOP_K = 5
MAX_INDEX_ROWS = 20_000      # cap for interactive indexing on a laptop
RANDOM_SEED = 42

SCHEMA_COLUMNS = [
    "question_id", "question_title", "question_body",
    "answer", "source_url", "is_duplicate",
]

# ---- Reddit (AskReddit) workspace ------------------------------------------------
REDDIT_DIR = DATA_DIR / "reddit"
REDDIT_DB_PATH = REDDIT_DIR / "askreddit.sqlite"
REDDIT_INDEX_DIR = REDDIT_DIR / "index"
TOP_ANSWERS_STORED = 5

# Match-strength bands per method: (strong >=, good >=). Scales differ between methods.
MATCH_BANDS = {"tfidf": (0.60, 0.35), "embeddings": (0.75, 0.55)}
METHOD_SHORT = {"tfidf": "Keyword", "embeddings": "Semantic AI"}
