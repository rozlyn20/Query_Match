"""Pre-build the search indexes for the AskReddit database (optional: the app builds the keyword
index automatically on first launch, but the semantic index takes a while, so build it here).

    python scripts/build_index.py                 # keyword index + topics
    python scripts/build_index.py --semantic      # also sentence embeddings (needs sentence-transformers)
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nlp.embedding_model import EmbeddingModel  # noqa: E402
from services.reddit_store import RedditStore  # noqa: E402
from services.search_service import SearchService  # noqa: E402
from services.topics import compute_topics  # noqa: E402
from utils import config  # noqa: E402


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default=str(config.REDDIT_DB_PATH))
    ap.add_argument("--index-dir", default=str(config.REDDIT_INDEX_DIR))
    ap.add_argument("--semantic", action="store_true", help="also build the sentence-embedding index")
    ap.add_argument("--topics", type=int, default=30, help="number of topics for the Explore page (0 = skip)")
    args = ap.parse_args(argv)

    store = RedditStore(args.db)
    df = store.frame()
    print(f"{len(df):,} questions loaded")

    t0 = time.time()
    service = SearchService(df, EmbeddingModel(), answers_fn=store.answers, index_dir=args.index_dir)
    print(f"keyword index: {service.index_notes[-1]} ({time.time() - t0:.0f}s, "
          f"{service.tfidf.vocabulary_size:,} terms)")

    if args.topics:
        t0 = time.time()
        assignment, labels = compute_topics(service.texts, args.topics)
        store.save_topics(df["question_id"].tolist(), assignment, labels)
        print(f"topics: {len(labels)} topics saved ({time.time() - t0:.0f}s)")

    if args.semantic:
        model = service.embedding_model
        ok, msg = model.is_available()
        if not ok:
            raise SystemExit(f"Semantic index not built: {msg}")
        t0 = time.time()

        def progress(done, total):
            rate = done / max(time.time() - t0, 1e-6)
            eta = (total - done) / max(rate, 1e-6)
            print(f"\r  encoding {done:>7,}/{total:,}  {rate:6.0f} q/s  ETA {eta / 60:4.1f} min", end="", flush=True)

        service.ensure_embeddings(progress)
        print(f"\nsemantic index built and cached in {config.CACHE_DIR} ({(time.time() - t0) / 60:.1f} min)")
    print("done")


if __name__ == "__main__":
    main()
