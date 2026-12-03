"""HTML building blocks for the QueryMatch UI.

Pure functions that return HTML strings (no Streamlit import) so they can be unit-tested and
previewed in a browser. EVERY piece of dataset text goes through esc(); links are limited to
http(s). Output is a single line: Markdown would otherwise break raw HTML on blank lines.
"""
from __future__ import annotations

import html
import re
import time

from utils import config


# ------------------------------------------------------------------ helpers
# Curation of FEATURED content only (landing list, example chips). Search results are never filtered.
_FEATURE_BLOCK = re.compile(r"\b(shit\w*|fuck\w*|ass|asses|arse|dick\w*|cock\w*|pussy|porn\w*|sex\w*|nsfw|nude\w*|naked|"
                            r"tits?|boobs?|bitch\w*|piss\w*|cum|rape\w*|nazi\w*|slut\w*|whore\w*|hooker\w*|cocaine|suicid\w*|"
                            r"kill\w*|murder\w*|drug\w*|genital\w*|penis|vagina|masturbat\w*|orgasm\w*)\b", re.IGNORECASE)


def featurable(*texts: str) -> bool:
    return not any(_FEATURE_BLOCK.search(t or "") for t in texts)


def esc(text: object) -> str:
    return html.escape("" if text is None else str(text), quote=True)


def text_html(text: object) -> str:
    """Escaped text with line breaks preserved (single line of HTML)."""
    return re.sub(r"(\r\n|\r|\n)+", "<br>", esc(text).strip())


def safe_url(url: object) -> str:
    url = "" if url is None else str(url).strip()
    return html.escape(url.replace(" ", "%20"), quote=True) if re.match(r"^https?://", url, re.I) else ""


def compact(markup: str) -> str:
    return " ".join(line.strip() for line in markup.splitlines() if line.strip())


def fmt_num(n: int | float | None) -> str:
    if n is None:
        return "-"
    n = int(n)
    if n < 1000:
        return str(n)
    if n < 10_000:
        return f"{n / 1000:.1f}".rstrip("0").rstrip(".") + "k"
    if n < 1_000_000:
        return f"{n // 1000}k"
    return f"{n / 1_000_000:.1f}".rstrip("0").rstrip(".") + "M"


def month_year(ts: int | None) -> str:
    return time.strftime("%b %Y", time.gmtime(int(ts))) if ts else ""


def plural(n: int, word: str) -> str:
    return f"{n:,} {word}" + ("" if n == 1 else "s")


# ------------------------------------------------------------------ icons (stroke icons use currentColor)
def icon(name: str, size: int = 16) -> str:
    s = f'width="{size}" height="{size}" viewBox="0 0 24 24" aria-hidden="true"'
    stroke = f'{s} fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"'
    paths = {
        "up": f'<svg {s} fill="currentColor"><path d="M12 3.5 21 14.5h-5.6V20.5H8.6V14.5H3z"/></svg>',
        "chat": f'<svg {stroke}><path d="M4 5.5h16v11H9.5L5 20.5v-4H4z"/></svg>',
        "clock": f'<svg {stroke}><circle cx="12" cy="12" r="8.5"/><path d="M12 7.5V12l3 2"/></svg>',
        "ext": f'<svg {stroke}><path d="M14 4h6v6M20 4l-9 9M18 14v5.5H4.5V6H10"/></svg>',
        "chev": f'<svg {stroke}><path d="m9 6 6 6-6 6"/></svg>',
        "spark": f'<svg {s} fill="currentColor"><path d="M12 2.5l2.2 6.3 6.3 2.2-6.3 2.2L12 19.5l-2.2-6.3L3.5 11l6.3-2.2z"/><path d="M19 15l.9 2.1L22 18l-2.1.9L19 21l-.9-2.1L16 18l2.1-.9z"/></svg>',
        "layers": f'<svg {stroke}><rect x="8" y="8" width="12" height="12" rx="2"/><path d="M16 8V6a2 2 0 0 0-2-2H6a2 2 0 0 0-2 2v8a2 2 0 0 0 2 2h2"/></svg>',
        "check": f'<svg {stroke}><circle cx="12" cy="12" r="9"/><path d="m8 12.5 2.8 2.8L16 9.5"/></svg>',
        "search": f'<svg {stroke}><circle cx="11" cy="11" r="6.5"/><path d="m20 20-4.2-4.2"/></svg>',
    }
    return paths[name]


def brand() -> str:
    mark = ('<svg width="30" height="30" viewBox="0 0 30 30" aria-hidden="true"><rect width="30" height="30" rx="9" fill="#4338CA"/>'
            '<circle cx="14" cy="14" r="6.2" fill="none" stroke="#fff" stroke-width="2.6"/>'
            '<path d="M18.6 18.6 23.5 23.5" stroke="#FF8A5B" stroke-width="3" stroke-linecap="round"/></svg>')
    return f'<div class="qm-brand">{mark}<span>Query<b>Match</b></span></div>'


def workspace_pill(label: str, ready: bool = True) -> str:
    return f'<div class="qm-ws"><span><i class="{"" if ready else "warn"}"></i>{esc(label)}</span></div>'


# ------------------------------------------------------------------ match strength
def match_band(method: str, score: float) -> str:
    strong, good = config.MATCH_BANDS.get(method, config.MATCH_BANDS["tfidf"])
    return "strong" if score >= strong else "good" if score >= good else "related"


def match_meter(method: str, score: float) -> str:
    pct = max(0.0, min(1.0, score)) * 100
    lit = max(1, min(5, round(pct / 20))) if pct > 0 else 0
    band = match_band(method, score)
    label = {"strong": "Strong match", "good": "Good match", "related": "Related"}[band]
    segs = "".join(f'<i class="{"on" if k < lit else ""}"></i>' for k in range(5))
    return (f'<span class="qm-match" data-band="{band}" title="Cosine similarity {score:.3f}">'
            f'<span class="qm-meter">{segs}</span>{pct:.0f}% {label.lower()}</span>')


# ------------------------------------------------------------------ question rows
def _answer_block(ans: dict, first: bool) -> str:
    votes = ans.get("votes")
    head = (f'<div class="qm-ans-head">{icon("up", 12)}{fmt_num(votes)}'
            f'<span>{"top answer" if first else "answer"}</span></div>') if votes is not None else \
           '<div class="qm-ans-head"><span>Answer</span></div>'
    return f'<div class="qm-ans">{head}<p>{text_html(ans.get("text", ""))}</p></div>'


def question_row(r, method: str = "tfidf", show_match: bool = True, more_answers: int = 2) -> str:
    url = safe_url(r.source_url)
    title = (f'<a class="qm-q-title" href="{url}" target="_blank" rel="noopener noreferrer">{esc(r.title)}</a>'
             if url else f'<span class="qm-q-title">{esc(r.title)}</span>')
    meter = match_meter(method, r.score) if show_match else ""
    if r.votes is not None:
        left = f'<div class="qm-votes">{icon("up", 20)}<b>{fmt_num(r.votes)}</b><small>votes</small></div>'
    else:
        left = f'<div class="qm-votes" style="color:var(--faint)"><b>{fmt_num(r.answer_count)}</b><small>answers</small></div>'
    answers = r.answers or []
    if answers:
        body = _answer_block(answers[0], True)
        rest = answers[1:1 + more_answers]
        if rest:
            n_hidden = max(len(rest), (r.answer_count or 0) - 1) if r.answer_count else len(rest)
            body += (f'<details class="qm-more"><summary>{icon("chev", 14)}Show {len(rest)} more answer'
                     f'{"" if len(rest) == 1 else "s"}</summary>'
                     + "".join(_answer_block(a, False) for a in rest) + "</details>")
    else:
        body = '<div class="qm-ans noans">No answer has been recorded for this question.</div>'
    meta = []
    if r.answer_count:
        meta.append(f'<span>{icon("chat", 15)}{plural(r.answer_count, "answer")}</span>')
    elif not answers:
        meta.append(f'<span>{icon("chat", 15)}No answers</span>')
    when = month_year(r.created) or (str(r.year) if r.year else "")
    if when:
        meta.append(f'<span>{icon("clock", 15)}{esc(when)}</span>')
    if getattr(r, "topic_label", None):
        meta.append(f'<span class="qm-chip">{esc(r.topic_label)}</span>')
    if url:
        label = "Open on Reddit" if "reddit.com" in url else "Open source"
        meta.append(f'<a href="{url}" target="_blank" rel="noopener noreferrer">{icon("ext", 15)}{label}</a>')
    return compact(f'<article class="qm-q">{left}<div><div class="qm-q-head">{title}{meter}</div>'
                   f'{body}<div class="qm-q-meta">{"".join(meta)}</div></div></article>')


def question_list(rows: list[str]) -> str:
    return f'<div class="qm-list">{"".join(rows)}</div>'


# ------------------------------------------------------------------ answer + verdict panels
def best_answer_panel(result, answer: dict, method: str, n_close: int) -> str:
    votes = answer.get("votes")
    pill = f'<span class="qm-pill-vote">{icon("up", 13)}{fmt_num(votes)} upvotes</span>' if votes is not None else ""
    url = safe_url(result.source_url)
    src = (f'<a href="{url}" target="_blank" rel="noopener noreferrer">{esc(result.title)}</a>' if url
           else f'<b>{esc(result.title)}</b>')
    basis = f"most upvoted answer among {n_close} close match{'es' if n_close != 1 else ''}"
    return compact(f'<section class="qm-best"><div class="qm-best-head">{icon("spark", 18)}Best answer</div>'
                   f'<p class="qm-best-text">{text_html(answer.get("text", ""))}</p>'
                   f'<div class="qm-best-foot">{pill}<span>From {src}</span>{match_meter(method, result.score)}'
                   f'<span style="color:var(--muted)">({basis})</span></div></section>')


def verdict_banner(report) -> str:
    best = report.best_match
    if report.is_potential_duplicate and best:
        url = safe_url(best.source_url)
        link = (f' <a href="{url}" target="_blank" rel="noopener noreferrer">Open the original</a>.' if url else "")
        n = len(report.matches)
        msg = (f'“{esc(best.title)}” is {best.percent:.0f}% similar to your question'
               f'{f", and {n - 1} more look alike" if n > 1 else ""}. Check it before asking again.{link}')
        return compact(f'<div class="qm-verdict dup">{icon("layers", 22)}<div><b>This may already have been asked</b><p>{msg}</p></div></div>')
    closest = f"The closest existing question is {best.percent:.0f}% similar." if best else ""
    return compact(f'<div class="qm-verdict new">{icon("check", 22)}<div><b>No close duplicate found</b><p>{closest} '
                   f'Nothing reaches your {report.threshold * 100:.0f}% duplicate threshold.</p></div></div>')


# ------------------------------------------------------------------ small blocks
def stat_tiles(items: list[tuple[str, str, str]]) -> str:
    tiles = "".join(f'<div class="qm-stat"><b>{esc(v)}</b><span>{esc(label)}</span>'
                    f'{f"<small>{esc(note)}</small>" if note else ""}</div>' for v, label, note in items)
    return f'<div class="qm-stats">{tiles}</div>'


def empty_state(title: str, body: str) -> str:
    return f'<div class="qm-empty"><b>{esc(title)}</b>{esc(body)}</div>'


def section_title(title: str, sub: str = "") -> str:
    return f'<h2 class="qm-h2">{esc(title)}</h2>' + (f'<p class="qm-h2-sub">{esc(sub)}</p>' if sub else "")


def result_bar(query: str, n: int, searched: int, ms: float, method_label: str) -> str:
    return compact(f'<div class="qm-resultbar"><h2>{plural(n, "result")} for “{esc(query)}”'
                   f'<span class="qm-modepill">{esc(method_label)}</span></h2>'
                   f'<span>{searched:,} questions searched in {ms:.0f} ms</span></div>')


def status_row(title: str, detail: str, badge: str, kind: str) -> str:
    return compact(f'<div class="qm-status"><b>{esc(title)}</b><span>{esc(detail)}</span>'
                   f'<span class="qm-badge {kind}">{esc(badge)}</span></div>')


def how_it_works() -> str:
    items = [("spark", "Finds meaning, not just words", "“Why am I always tired?” also finds “What makes me exhausted all day?”"),
             ("layers", "Catches repeat questions", "See whether a question was already asked, and how closely, before you post it."),
             ("chat", "Surfaces the best answers", "Answers come from the closest questions and are ranked by community upvotes.")]
    cells = "".join(f'<div>{icon(i, 26)}<b>{esc(t)}</b><p>{esc(d)}</p></div>' for i, t, d in items)
    return f'<div class="qm-how">{cells}</div>'


def footer(text: str) -> str:
    return f'<div class="qm-foot">{esc(text)}</div>'
