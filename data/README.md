# Data

## AskReddit (real data)
Place `reddit_questions_csv.zip` and `reddit_answers_csv.zip` anywhere and run
`python scripts/build_reddit_dataset.py --questions <file> --answers <file>`. Raw format: semicolon separated;
questions `id;text;votes;timestamp;datetime`, answers `;q_id;text;votes`. Output (git-ignored, regenerated on demand):
`data/reddit/askreddit.sqlite` and `data/reddit/index/`.

## `sample_questions.csv` — SAMPLE DATA
50 questions in 14 paraphrase groups + 8 standalone questions, written for demonstration
(regenerate with `python scripts/make_sample_data.py`). Answers are short original summaries.
**They are not real Reddit / Stack Overflow / Quora posts** and have no source URLs.
Column `group_id` (optional) lets QueryMatch derive labelled pairs (same group = duplicate)
so the evaluation code can be demonstrated. The sample is far too small for real benchmark numbers.

## Expected CSV format (your own data)
| column | required | notes |
|---|---|---|
| `question_title` | yes (or `question_body`) | aliases accepted: `title`, `question`, `query` |
| `question_body` | no | aliases: `body`, `content`, `description` |
| `answer` | no | rows without an answer are searchable but never recommended as answers |
| `question_id` | no | generated if missing; made unique if repeated |
| `source_url` | no | only `http(s)://` links are kept |
| `is_duplicate` | no | 0/1, true/false, yes/no |
| `group_id` | no | same value = same question asked differently (enables evaluation on your own data) |

Missing titles fall back to the body; empty rows, identical records and malformed rows are cleaned/skipped
and reported on the *Dataset Management* page.

## Labelled pairs (for evaluation) — Quora Question Pairs
Columns `question1, question2, is_duplicate` (GLUE-QQP uses `label`; also accepted). `.tsv` works too.

* **Kaggle** (needs a free account and accepting the competition rules):
  https://www.kaggle.com/c/quora-question-pairs → download `train.csv` (404,290 labelled pairs).
* **GLUE QQP via Hugging Face** (`pip install datasets`):
  ```python
  from datasets import load_dataset
  load_dataset("nyu-mll/glue", "qqp")["train"].to_pandas().to_csv("data/qqp_train.csv", index=False)
  ```
* Quora's terms of service apply (academic / non-commercial use). Cite the dataset in your report.

## Stack Exchange question–answer data
1. Download a *small* site dump (e.g. `ai.stackexchange.com.7z`) from https://archive.org/details/stackexchange.
   Stack Exchange announced in 2024 that the data dump would move to its own infrastructure, so check their
   current data-dump page if the archive.org copy is out of date. Licence: CC BY-SA — give attribution.
2. Extract `Posts.xml` with 7-Zip.
3. Convert (keeps questions that have an accepted answer, builds source URLs):
   `python scripts/convert_stackexchange.py Posts.xml --site ai.stackexchange.com --limit 20000 -o data/ai_se.csv`
4. Upload `data/ai_se.csv` on the *Dataset Management* page.
