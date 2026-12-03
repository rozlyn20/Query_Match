"""Tiny AskReddit-style fixture in the REAL raw format (semicolons, CRLF, padded ids, doubled quotes)."""
from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

TOPICS = ["movie scene made you cry", "quit smoking best way", "won the lottery first thing", "worst job interview ever",
          "favorite childhood video game", "why do cats purr loudly", "learn a new language fast", "scariest thing that happened"]


def make_raw(folder: Path):
    folder.mkdir(parents=True, exist_ok=True)
    qpath, apath = folder / "reddit_questions.csv", folder / "reddit_answers.csv"
    rows, answers = [], []
    n = 0
    for t, topic in enumerate(TOPICS):
        for v in range(6):
            n += 1
            qid = f"{t}{v}x{n:02d}"[:5].ljust(6, "/") if n % 3 == 0 else f"q{n:05d}"          # some ids padded with '/'
            text = (f'What is the {topic}? ""variant {v}""' if v == 0 else f"{['Tell me about', 'Reddit,', 'What is'][v % 3]} {topic}?")
            rows.append([qid, text, 1000 * (v + 1) * (t + 1) if v else 3, 1_600_000_000 + n * 86400 * 30, "x"])
            if n % 7 != 0:                                                              # a few questions without answers
                for a in range(8):
                    body = ("[deleted]" if a == 7 else '"Quoted wisdom about ' + topic + '." "' if a == 1
                            else f"Answer {a} about {topic} &amp; more\nsecond line")
                    answers.append([len(answers), qid, body, 50 * (8 - a) + n])
    with open(qpath, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, delimiter=";", lineterminator="\r\n")
        w.writerow(["id", "text", "votes", "timestamp", "datetime"])
        w.writerows(rows)
    with open(apath, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, delimiter=";", lineterminator="\r\n")
        w.writerow(["", "q_id", "text", "votes"])
        w.writerows([[i, q, t, f"{v}.0"] for i, q, t, v in answers])
    return qpath, apath, rows, answers


def build_db(folder: Path) -> Path:
    from scripts.build_reddit_dataset import main
    q, a, _, _ = make_raw(folder)
    out = folder / "askreddit.sqlite"
    main(["--questions", str(q), "--answers", str(a), "--out", str(out), "--top-answers", "3"])
    return out
