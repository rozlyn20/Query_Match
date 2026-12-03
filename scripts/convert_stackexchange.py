"""Convert a Stack Exchange `Posts.xml` dump into a QueryMatch CSV.

Only questions that have an ACCEPTED answer are exported.

    python scripts/convert_stackexchange.py Posts.xml --site ai.stackexchange.com --limit 20000 -o data/ai_se.csv
"""
import argparse
import html
import re
import xml.etree.ElementTree as ET

import pandas as pd

TAG = re.compile(r"<[^>]+>")


def text(s: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(TAG.sub(" ", s or ""))).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("posts_xml")
    ap.add_argument("--site", default="stackoverflow.com", help="used to build source_url")
    ap.add_argument("--limit", type=int, default=20000)
    ap.add_argument("-o", "--output", default="data/stackexchange.csv")
    a = ap.parse_args()

    questions, wanted = {}, set()
    for _, el in ET.iterparse(a.posts_xml, events=("end",)):
        if el.tag == "row" and el.get("PostTypeId") == "1" and el.get("AcceptedAnswerId"):
            questions[el.get("Id")] = (el.get("Title", ""), el.get("Body", ""), el.get("AcceptedAnswerId"))
            wanted.add(el.get("AcceptedAnswerId"))
        el.clear()
        if len(questions) >= a.limit * 2:      # cheap guard for huge dumps
            break
    answers = {}
    for _, el in ET.iterparse(a.posts_xml, events=("end",)):
        if el.tag == "row" and el.get("PostTypeId") == "2" and el.get("Id") in wanted:
            answers[el.get("Id")] = el.get("Body", "")
        el.clear()
    rows = []
    for qid, (title, body, acc) in questions.items():
        if acc in answers:
            rows.append(dict(question_id=qid, question_title=text(title), question_body=text(body)[:1500],
                             answer=text(answers[acc]), source_url=f"https://{a.site}/questions/{qid}",
                             is_duplicate=""))
        if len(rows) >= a.limit:
            break
    pd.DataFrame(rows).to_csv(a.output, index=False)
    print(f"Wrote {len(rows)} questions to {a.output}")


if __name__ == "__main__":
    main()
