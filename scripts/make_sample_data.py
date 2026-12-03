"""Generate data/sample_questions.csv.

IMPORTANT: this is SAMPLE DATA written for demonstration. The questions are
paraphrase groups and the answers are short original summaries. They are NOT
real Reddit / Stack Overflow / Quora posts and have no source URLs.

Columns: question_id, question_title, question_body, answer, source_url,
is_duplicate (1 = re-asks an earlier question of its group), group_id.
"""
from pathlib import Path

import pandas as pd

# (group_id, [(title, body, answer), ...])  -- first item = canonical question
GROUPS = [
    ("react_render", [
        ("Why is my React component rendering twice?", "In development my component logs twice on every mount.",
         "In development, React.StrictMode intentionally renders components (and runs effects) twice to surface impure rendering and missing cleanup. This does not happen in production builds. Other causes of extra renders are state updates inside effects without proper dependencies and creating new object or function props on every render; React.memo, useMemo and useCallback can help where it matters."),
        ("Why does React render my component multiple times?", "", ""),
        ("What causes unnecessary re-renders in React?", "", ""),
    ]),
    ("venv", [
        ("How do I create a virtual environment in Python?", "",
         "Run `python -m venv .venv` in the project folder, then activate it: `.venv\\Scripts\\activate` on Windows or `source .venv/bin/activate` on macOS/Linux. Install packages with pip while it is active and record them with `pip freeze > requirements.txt`."),
        ("What is the command to make a Python venv?", "", ""),
        ("How to set up an isolated Python environment for a project?", "", ""),
    ]),
    ("reverse_string", [
        ("How do I reverse a string in Python?", "",
         "Use slicing: `s[::-1]`. Alternatively `''.join(reversed(s))`. Strings are immutable, so both return a new string."),
        ("What is the easiest way to flip a string backwards in Python?", "", "Slice it with a negative step: `s[::-1]`."),
        ("Python reverse the characters of a text", "", ""),
    ]),
    ("git_undo_commit", [
        ("How do I undo my last git commit?", "",
         "`git reset --soft HEAD~1` undoes the commit but keeps changes staged; `git reset --mixed HEAD~1` (default) keeps them unstaged; `git reset --hard HEAD~1` discards them. If the commit was already pushed, prefer `git revert HEAD`, which adds a new commit instead of rewriting history."),
        ("How can I revert the most recent commit in Git?", "", ""),
        ("Remove the last commit but keep my changes in git", "", ""),
    ]),
    ("list_tuple", [
        ("What is the difference between a list and a tuple in Python?", "",
         "Lists are mutable; tuples are immutable. Tuples are slightly smaller and faster, can be dictionary keys when all items are hashable, and signal fixed-structure data such as coordinates. Use lists for collections that change."),
        ("Python lists vs tuples: when should I use which?", "", ""),
        ("Are tuples immutable in Python and how do they differ from lists?", "", ""),
    ]),
    ("css_center", [
        ("How do I center a div horizontally and vertically with CSS?", "",
         "Make the parent a flex container: `display:flex; justify-content:center; align-items:center;` and give it a height such as `min-height:100vh`. `display:grid; place-items:center;` on the parent also works."),
        ("What is the best way to center an element in the middle of the page using CSS?", "", ""),
        ("CSS centre a box both vertically and horizontally", "", ""),
    ]),
    ("merge_dicts", [
        ("How do I merge two dictionaries in Python?", "",
         "In Python 3.9+ use `a | b`. In earlier 3.x versions use `{**a, **b}`. To modify a dictionary in place use `a.update(b)`. When keys overlap, the value from the right-hand dictionary wins."),
        ("Combine two dicts into one in Python", "", ""),
        ("How can I update a dictionary with the values of another dictionary?", "", "Call `a.update(b)`; existing keys are overwritten by the values from `b`."),
    ]),
    ("sql_joins", [
        ("What is the difference between INNER JOIN and LEFT JOIN in SQL?", "",
         "INNER JOIN returns only rows with matching values in both tables. LEFT JOIN returns all rows of the left table plus matching rows of the right table; where there is no match the right-side columns are NULL. Use LEFT JOIN when you must keep unmatched left rows."),
        ("SQL inner join vs left join explained", "", ""),
        ("When should I use a LEFT JOIN instead of an INNER JOIN?", "", ""),
    ]),
    ("is_vs_eq", [
        ("What is the difference between `is` and `==` in Python?", "",
         "`==` compares values for equality, while `is` checks whether two names refer to the very same object. Use `is` for singletons such as `None` (`x is None`) and `==` for comparing values."),
        ("Python == versus the is operator", "", ""),
        ("When should I use 'is' instead of equals in Python?", "", ""),
    ]),
    ("cors", [
        ("How do I fix a CORS error in my web application?", "",
         "CORS is enforced by the browser: the server must send an `Access-Control-Allow-Origin` header that permits your page's origin. Fix it on the server (e.g. a CORS middleware allowing your front-end origin, methods and headers) or proxy the API through your own domain during development. Disabling browser security is not a real fix."),
        ("Browser says request blocked by CORS policy, no Access-Control-Allow-Origin header", "", ""),
        ("Why am I getting cross-origin request blocked when calling my API?", "", ""),
    ]),
    ("pandas_encoding", [
        ("Why does pandas read_csv raise UnicodeDecodeError?", "",
         "The file is probably not UTF-8. Pass the right encoding, e.g. `pd.read_csv(path, encoding='latin-1')` or `'cp1252'` for files exported from Windows tools. If unsure, detect it with `charset-normalizer` or `chardet`."),
        ("pandas read_csv: utf-8 codec can't decode byte", "", ""),
        ("How do I read a CSV file with a different text encoding in pandas?", "", ""),
    ]),
    ("overfitting", [
        ("What is overfitting in machine learning and how can I prevent it?", "",
         "Overfitting means the model memorises noise in the training data and generalises poorly. Remedies: more data, a simpler model, regularisation (L1/L2, dropout), early stopping, cross-validation to detect it, and data augmentation."),
        ("How do I stop my model from overfitting the training data?", "", ""),
        ("My model has high training accuracy but low test accuracy, what should I do?", "", ""),
    ]),
    ("docker_cleanup", [
        ("How do I stop and remove all Docker containers?", "",
         "`docker stop $(docker ps -q)` stops running containers and `docker rm $(docker ps -aq)` removes all containers. `docker container prune` removes only stopped ones. In PowerShell use `docker ps -q | ForEach-Object { docker stop $_ }`."),
        ("Delete every docker container command", "", ""),
        ("What is the command to clean up stopped Docker containers?", "", ""),
    ]),
    ("sort_dict", [
        ("How do I sort a dictionary by value in Python?", "",
         "Use `dict(sorted(d.items(), key=lambda kv: kv[1]))`. Dictionaries keep insertion order in Python 3.7+. Add `reverse=True` for descending order."),
        ("Order a Python dict by its values", "", ""),
        ("Python sort dict items by value descending", "", ""),
    ]),
]

SINGLETONS = [  # (title, body, answer)
    ("What is the time complexity of binary search?", "", "O(log n), and the data must be sorted."),
    ("How do I read a file line by line in Python?", "", "Use `with open(path) as f:` and iterate `for line in f:`; the file is read lazily."),
    ("What does the async keyword do in JavaScript?", "", "It marks a function as asynchronous: it always returns a Promise and may use `await` inside."),
    ("How do I add a column to a pandas DataFrame?", "", "Assign to a new column name, e.g. `df['new'] = values`, or use `df.assign(new=values)`."),
    ("How do I reverse a list in Python?", "", "Use `lst.reverse()` to reverse in place, or `lst[::-1]` / `list(reversed(lst))` for a new list."),
    ("How do I undo git add?", "", "Unstage a file with `git restore --staged <file>` (or `git reset <file>`)."),
    ("What is a REST API?", "", ""),
    ("Why is my Python script slow when looping over a large DataFrame?", "", ""),
]


def build() -> pd.DataFrame:
    rows, n = [], 0
    for gid, items in GROUPS:
        for pos, (title, body, answer) in enumerate(items):
            n += 1
            rows.append(dict(question_id=f"S{n:03d}", question_title=title, question_body=body,
                             answer=answer, source_url="", is_duplicate=int(pos > 0), group_id=gid))
    for title, body, answer in SINGLETONS:
        n += 1
        rows.append(dict(question_id=f"S{n:03d}", question_title=title, question_body=body,
                         answer=answer, source_url="", is_duplicate=0, group_id=""))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    out = Path(__file__).resolve().parent.parent / "data" / "sample_questions.csv"
    df = build()
    df.to_csv(out, index=False, encoding="utf-8")
    print(f"Wrote {len(df)} rows to {out} ({(df.answer != '').sum()} with answers)")
