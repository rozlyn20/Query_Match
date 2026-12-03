"""Approach 2: dense sentence embeddings (all-MiniLM-L6-v2).

The model is downloaded from Hugging Face on first use (~90 MB, needs internet
once, then cached locally by the library). Loading is lazy: importing this
module never imports torch. If the model cannot be loaded an
EmbeddingUnavailableError with a helpful message is raised so callers can fall
back to TF-IDF.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from nlp.preprocessing import light_clean
from utils import config


class EmbeddingUnavailableError(RuntimeError):
    pass


class EmbeddingModel:
    key = "embeddings"
    name = "Sentence Embeddings (MiniLM) + Cosine"

    def __init__(self, model_name: str = config.EMBEDDING_MODEL_NAME, batch_size: int = 64,
                 cache_dir: Path | str | None = None):
        self.model_name = model_name
        self.batch_size = batch_size
        self.cache_dir = Path(cache_dir or config.CACHE_DIR)
        self._model = None
        self._error: str | None = None

    # ----------------------------------------------------------- loading
    def load(self):
        if self._model is not None:
            return self._model
        if self._error:
            raise EmbeddingUnavailableError(self._error)
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            self._error = ("The 'sentence-transformers' package is not installed. "
                           "Run: pip install sentence-transformers")
            raise EmbeddingUnavailableError(self._error) from exc
        try:
            self._model = SentenceTransformer(self.model_name)
        except Exception as exc:  # network errors, corrupted cache, ...
            self._error = (f"Could not load the model '{self.model_name}'. The first run needs "
                           "internet access to download it from Hugging Face (~90 MB). "
                           f"Details: {exc}")
            raise EmbeddingUnavailableError(self._error) from exc
        return self._model

    def retry(self) -> None:
        """Forget a previous load failure (e.g. after reconnecting to the internet)."""
        self._error = None

    def is_available(self) -> tuple[bool, str]:
        try:
            self.load()
            return True, ""
        except EmbeddingUnavailableError as exc:
            return False, str(exc)

    # ----------------------------------------------------------- encoding
    def fit(self, texts=None) -> "EmbeddingModel":
        return self   # pretrained: nothing to fit

    def _cache_path(self, texts: list[str]) -> Path:
        digest = hashlib.sha1((self.model_name + "\x00" + "\x00".join(texts)).encode("utf-8"))
        return self.cache_dir / f"emb_{digest.hexdigest()}.npy"

    def is_installed(self) -> bool:
        import importlib.util
        import sys
        if "sentence_transformers" in sys.modules:
            return sys.modules["sentence_transformers"] is not None
        try:
            return importlib.util.find_spec("sentence_transformers") is not None
        except (ValueError, ImportError):
            return False

    def is_cached(self, texts) -> bool:
        """True if embeddings for exactly these texts are already stored on disk."""
        return self._cache_path([light_clean(t) for t in texts]).exists()

    def encode(self, texts, cache: bool = False, progress=None, chunk: int = 2048) -> np.ndarray:
        """Return L2-normalised embeddings (cosine similarity == dot product).

        progress(done, total) is called after every chunk (used for the UI progress bar).
        """
        cleaned = [light_clean(t) for t in texts]
        path = self._cache_path(cleaned) if cache else None
        if path is not None and path.exists():
            try:
                return np.load(path)
            except Exception:
                pass   # corrupted cache -> recompute
        model = self.load()
        parts = []
        for start in range(0, len(cleaned), chunk):
            part = model.encode(cleaned[start:start + chunk], batch_size=self.batch_size,
                                convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
            parts.append(np.asarray(part, dtype=np.float32))
            if progress:
                progress(min(start + chunk, len(cleaned)), len(cleaned))
        vectors = np.vstack(parts) if parts else np.zeros((0, 384), dtype=np.float32)
        if path is not None:
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(".tmp.npy")
                np.save(tmp, vectors)
                tmp.replace(path)
            except OSError:
                pass   # cache is an optimisation only
        return vectors
