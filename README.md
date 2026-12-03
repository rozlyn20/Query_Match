# QueryMatch: semantic question search and answer recommendation

QueryMatch finds questions that mean the same thing, flags repeats before you post, and recommends the most
upvoted answers from questions that were already answered. It runs on the real **AskReddit** dataset
(189,565 questions, 5.6 million answers) and compares two approaches: **TF-IDF + cosine** (keyword) and
**sentence embeddings (all-MiniLM-L6-v2) + cosine** (semantic).

## Quick start with the AskReddit data (Windows, PowerShell)
```powershell
cd QueryMatch
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -c "import nltk; [nltk.download(p) for p in ('stopwords','wordnet','omw-1.4')]"

# 1. Build the database from your two exports (about 1 minute). zip or csv both work.
python scripts/build_reddit_dataset.py --questions reddit_questions_csv.zip --answers reddit_answers_csv.zip

# 2. Build the search indexes and topics (about 1 to 2 minutes)
python scripts/build_index.py

# 3. Optional but recommended: semantic (meaning-based) search. Downloads the ~90 MB model once.
python scripts/build_index.py --semantic

streamlit run app.py
```
Step 3 encodes all 189,565 questions once (roughly 5 to 20 minutes on a laptop CPU, progress and ETA are shown) and
caches the vectors in `data/cache`. You can also build it later from the app (Search or Data page). Without it the
app works in keyword mode. `--max-questions 50000` on step 1 keeps only the 50k most upvoted questions for faster builds.

## What the app does
| Page | Purpose |
|---|---|
| Search | Ask anything. Get a **Best answer**, a duplicate verdict and a ranked list of similar questions with top answers, upvotes, match strength and a link to the Reddit thread. Filters: mode, answered only, minimum upvotes, years, duplicate threshold. Landing shows popular questions and topics. |
| Check a question | Paste a question you plan to post. See whether it was already asked and what people answered. |
| Explore | Browse all questions by topic, year, popularity, with pagination. |
| Insights | Model quality (precision, recall, F1, confusion matrix, Precision@K, Recall@K, MRR, speed) on labelled pairs, and an "under the hood" inspector for the NLP pipeline. |
| Data | Workspace switch (AskReddit / sample / your CSV), index status, semantic index build, CSV import and validation. |

Searches are shareable: the question is stored in the page URL (`?q=...`).

## How the Reddit data is handled
* `scripts/build_reddit_dataset.py` repairs the raw export: ids padded with `/` (`9c784/`), doubled quotes,
  answers scraped as `"text" "`, HTML entities, empty and `[deleted]`/`[removed]` answers.
* Only the **top 5 answers per question by upvotes** are stored (806,690 answers) plus the true answer count, in a
  SQLite file (`data/reddit/askreddit.sqlite`). The 970 MB answers file is streamed in chunks and never loaded whole.
* The keyword index is saved to `data/reddit/index` and loaded in about a second. It is tied to the preprocessing
  backend (NLTK vs built-in fallback), so if you change backend it is rebuilt automatically.
* **Evaluation honesty:** the Reddit data has no duplicate labels, so no accuracy number is claimed for it. Quality
  is measured on labelled pairs (Quora Question Pairs, or the bundled sample) on the Insights page.
* Content note: questions and answers are user-generated and can contain strong language. Search results are not
  filtered; the landing list and example chips are curated.

## 1. Problem statement
Q&A sites and support desks receive the same question phrased many ways ("Why is my React component rendering
twice?" / "Why does React render my component multiple times?"). Keyword search misses paraphrases, so duplicates
pile up and existing answers go unused.

## 2. Objectives
1. Preprocess text consistently for indexed questions and user queries.
2. Represent questions with sparse (TF-IDF) and dense (embedding) features.
3. Measure similarity (cosine) and rank questions.
4. Flag potential duplicates with a user-adjustable threshold.
5. Recommend answers only from records that really have an answer.
6. Evaluate both approaches honestly on labelled data (validation-tuned threshold, held-out test).

## 3. NLP concepts used
Tokenization · stop-word removal (keeping negations and question words) · lemmatization · TF-IDF with n-grams ·
cosine similarity · Transformer sentence embeddings · thresholding · top-K retrieval · K-Means clustering ·
precision / recall / F1 / confusion matrix · Precision@K / Recall@K / MRR.
See **[docs/NLP_ALGORITHMS.md](docs/NLP_ALGORITHMS.md)** for explanations you can use in your viva.

## 4. Architecture
```
 Streamlit UI (app.py, ui/)
        │
 services/  dataset_loader ─► search_service ─► recommendation_service
        │                         │  (index: TF-IDF matrix + cached embedding matrix)
 nlp/   preprocessing ─► tfidf_model / embedding_model ─► similarity ─► clustering
        │
 evaluation/  metrics ─► evaluate (split, classification, retrieval) ─► model_comparison (tables, charts)
```
Fallbacks: no NLTK data → built-in stop-words + rule-based lemmatizer; no embedding model → TF-IDF (with a notice).

## 5. Project structure
```
QueryMatch/
├── app.py                      Streamlit entry point
├── requirements.txt  README.md  .gitignore  .streamlit/config.toml
├── data/                       sample_questions.csv (SAMPLE DATA), README.md (dataset instructions)
├── nlp/                        preprocessing.py tfidf_model.py embedding_model.py similarity.py clustering.py
├── services/                   dataset_loader.py reddit_store.py search_service.py recommendation_service.py topics.py
├── evaluation/                 metrics.py evaluate.py model_comparison.py
├── ui/                         components.py (HTML), state.py, page_search.py, page_explore.py, page_insights.py, page_data.py
├── utils/config.py             paths, defaults, method names
├── scripts/                    build_reddit_dataset.py build_index.py make_sample_data.py convert_stackexchange.py
├── tests/                      test_core.py test_reddit.py smoke_ui.py fixtures.py
├── docs/NLP_ALGORITHMS.md      algorithm explanations
├── assets/theme.css  results/  (evaluation outputs are written to results/)
```

## 6. Installation (Windows, PowerShell)
Python 3.10–3.12 is recommended.
```powershell
cd QueryMatch
py -m venv .venv
.venv\Scripts\Activate.ps1          # if blocked: Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
python -m pip install --upgrade pip
pip install -r requirements.txt
python -c "import nltk; [nltk.download(p) for p in ('stopwords','wordnet','omw-1.4')]"
```
Optional but recommended — download the embedding model now (about 90 MB, needs internet **once**; it is cached
afterwards by Hugging Face and works offline):
```powershell
python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"
```
`sentence-transformers` installs PyTorch (a large download). If you want a smaller CPU build, install it first:
`pip install torch --index-url https://download.pytorch.org/whl/cpu`.

## 7. Run the application
```powershell
streamlit run app.py
```
Open http://localhost:8501. If no AskReddit database exists yet, the bundled **sample data** loads (clearly labelled) and the Data page shows the build commands.
No API keys or paid services are used.

## 8. Using the app
| Page | What to do |
|---|---|
| Home | See dataset statistics and run a quick search. |
| Similar Question Search | Pick the method in the sidebar, ask a question, see top-K similar questions (similarity %, answers, source links) and a *Recommended answers* tab (answered records only). |
| Duplicate Detection | Enter a question, move the threshold slider, read the verdict and matched questions. |
| NLP Pipeline | Diagram of the pipeline; type any text to see every preprocessing stage, TF-IDF weights and the embedding. |
| Model Comparison | Run the evaluation on labelled pairs and view tables and charts. |
| Topic Clusters | K-Means topic groups with representative questions. |
| Dataset Management | Upload a CSV/TSV, validate it, preview it, rebuild the index. |

## 9. Datasets
See [data/README.md](data/README.md) for the CSV format and download instructions (Quora Question Pairs via Kaggle
or GLUE-QQP; Stack Exchange dumps + `scripts/convert_stackexchange.py`).

## 10. Evaluate both models
```powershell
# Quick demo on the bundled sample (NOT a benchmark: only a few dozen pairs)
python -m evaluation.evaluate --sample

# Real evaluation on Quora Question Pairs (random subset; embeddings are slow on a CPU)
python -m evaluation.evaluate --pairs data\quora_train.csv --max-pairs 20000
```
Evaluation protocol: stratified train / validation / test split → TF-IDF vocabulary fitted on train → threshold
chosen on **validation** → metrics reported on **test**. Two separate evaluations are produced:
1. **Duplicate classification:** precision, recall, F1, accuracy, confusion matrix.
2. **Duplicate retrieval:** Precision@K, Recall@K, Hit@K, MRR, query time (a proxy for answer recommendation; answer
   correctness itself needs answer-level labels, which Quora pairs lack).

Outputs are written to `results/`: `comparison_results.json`, `comparison_summary.csv`, `retrieval_at_k.csv`,
`metrics.png`, `confusion_matrix.png`, `threshold_selection.png`, `retrieval_at_k.png`, `latency.png`.
Every number is computed from dataset labels; nothing is hard-coded. The same evaluation is available on the
*Model Comparison* page.

## 11. Tests
```powershell
python -m tests.test_core      # 21 tests: preprocessing, search, loader, metrics, no-leakage, fallbacks, ...
python -m tests.test_reddit    # ETL, store, filters, persisted index, best-answer rule, HTML safety
python -m tests.smoke_ui       # drives every page and interaction against a stub Streamlit module
```

## 12. Expected outputs
* TF-IDF search finds questions that share words; embedding search additionally finds paraphrases with few shared
  words (e.g. "flip a string backwards" → "reverse a string").
* Scores are shown as percentages; the two methods have different score scales, so use a different threshold for each.
* Without internet on first use of embeddings, the app shows a clear notice and continues with TF-IDF.

## 13. Limitations and future work
* Duplicate decisions are threshold-based and can be wrong; a high score never guarantees an exact duplicate.
* Quora duplicate labels are noisy and sparse (unlabelled true duplicates count as errors in retrieval).
* English only; MiniLM truncates very long questions (about 256 word pieces); question bodies are concatenated with titles.
* Embedding all questions of a large dataset on a CPU is slow the first time (vectors are then cached in `data/cache`).
* Future work: fine-tune a bi-encoder on your domain, cross-encoder re-ranking, approximate nearest-neighbour index
  (FAISS) for millions of questions, hybrid TF-IDF + embedding scores, answer-level relevance evaluation, multilingual models.

## Troubleshooting
* *Torch / "torch.classes" warnings in the Streamlit console:* run `streamlit run app.py --server.fileWatcherType none`.
* *Model download blocked:* download once on another network, or keep using TF-IDF.
* *Hugging Face symlink warning on Windows:* harmless; set `HF_HUB_DISABLE_SYMLINKS_WARNING=1` to hide it.
