"""
Skillscope · Daily job matches for one CV
=========================================
Every time it runs (by hand, or once a morning with Windows Task Scheduler):

  1. (optional, --download) collects today's new postings with scripts/adzuna_daily.py
  2. loads the open postings saved in the last 30 days (Adzuna + Greenhouse/Lever + JSearch files)
  3. ranks them against your CV by meaning (same embeddings and filters as the app)
  4. keeps only postings it has NOT reported before -> each day you see only what is new
  5. writes a short report  daily_matches/matches_<date>_<time>.md  (never overwrites)
  6. (optional) emails the report to you, if EMAIL_* is set in .env

It only searches and reports. It never applies to any job.

Usage (from the project folder):
  .venv\\Scripts\\python.exe scripts\\daily_matches.py                       # rank what is already saved
  .venv\\Scripts\\python.exe scripts\\daily_matches.py --download            # collect new postings first
  .venv\\Scripts\\python.exe scripts\\daily_matches.py --cv data\\cv_examples\\my_cv.pdf --level Junior --state NY

Optional email (.env), e.g. Gmail with an "app password" (never your normal password):
  EMAIL_TO=you@example.com
  EMAIL_FROM=you@gmail.com
  EMAIL_PASSWORD=your_app_password
  EMAIL_SMTP=smtp.gmail.com
"""
import argparse
import json
import os
import smtplib
import subprocess
import sys
from datetime import date, datetime
from email.message import EmailMessage
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import src.adzuna as adzuna                           # noqa: E402
from src.chunking import chunk_text, load_tokenizer   # noqa: E402
from src.matching import LEVEL_WINDOW, embed_cv       # noqa: E402
from src.roles import role_family                     # noqa: E402
from src.fetch_posting import fetch_description  # noqa: E402
from src.skills import expand_skills, extract_skills  # noqa: E402

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"                 # same model as the app and notebook 04
EMB_CACHE = ROOT / "data" / "processed" / "adzuna" / "open_jobs_embeddings_cache.npz"   # shared with the app
OUT_DIR = ROOT / "daily_matches"                                       # personal data: keep it out of git
SEEN_FILE = OUT_DIR / "already_reported.json"
DEFAULT_CV = ROOT / "examples" / "CV_Maya_Rodriguez_NYC.pdf"        # fictional sample CV in the repo


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------
def read_cv(path):
    path = Path(path)
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader
        return "\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
    return path.read_text(encoding="utf-8", errors="ignore")


def saved_postings():
    """Open postings saved by the collection scripts, published in the last 30 days."""
    files = ([f for f in adzuna.saved_files(ROOT) if f.parent.name == "adzuna"]
             + sorted((ROOT / "data" / "raw" / "greenhouse").glob("*.csv"))
             + sorted((ROOT / "data" / "raw" / "jsearch").glob("*.csv")))
    df = adzuna.load_saved(files)
    if df.empty:
        return df
    df = adzuna.prepare(df)
    df["role"] = df["title"].map(role_family)
    return df.drop_duplicates("adzuna_id").reset_index(drop=True)


def embed_postings(df, model):
    """Vectors for the postings; each posting is embedded once and kept in the cache the app also uses."""
    cache = {}
    if EMB_CACHE.exists():
        z = np.load(EMB_CACHE)
        cache = dict(zip(z["ids"].tolist(), z["emb"]))
    ids = df["adzuna_id"].astype(str).tolist()
    missing = [i for i in dict.fromkeys(ids) if i not in cache]
    if missing:
        print(f"Embedding {len(missing)} new postings…")
        sub = df.set_index(df["adzuna_id"].astype(str)).loc[missing]
        texts = (sub["title"].fillna("") + ". " + sub["description"].fillna("")).tolist()
        vecs = model.encode(texts, batch_size=64, normalize_embeddings=True, convert_to_numpy=True)
        cache.update(zip(missing, vecs.astype(np.float32)))
        EMB_CACHE.parent.mkdir(parents=True, exist_ok=True)
        np.savez(EMB_CACHE, ids=np.array(list(cache.keys())), emb=np.stack(list(cache.values())))
    return np.stack([cache[i] for i in ids])


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def money(x):
    return f"${x / 1000:,.0f}k" if pd.notna(x) else "?"


def skills_vs_cv(title, snippet, url, cv_skills):
    """Skills a posting asks for that the CV has / misses.

    Adzuna gives only ~500 characters, so we first try to read the full description on the posting's page
    (one page per posting, only for the few postings in the report, robots.txt respected). If the page can't
    be read, the snippet is used. Returns (have, missing, used_full_description)."""
    text, _ = fetch_description(url)
    job = set(extract_skills(f"{title}. {text or snippet or ''}"))
    return sorted(job & cv_skills), sorted(job - cv_skills), bool(text)


def skills_line(have, miss, full):
    return f"✅ you have: {', '.join(have) or '–'} · ❌ to learn: {', '.join(miss) or '–'}"


def report(top, args, cv_skills, n_pool, n_new_pool):
    lines = [f"# Your new job matches – {date.today():%d %b %Y}", "",
             f"CV: `{Path(args.cv).name}` · level {args.level} · state {args.state or 'any'} · "
             f"{'only postings with a published salary' if not args.any_salary else 'all postings'}", "",
             f"Checked {n_pool} open postings; {n_new_pool} were not in an earlier report. Top {len(top)}:", ""]
    if top.empty:
        lines.append("_Nothing new today that fits your filters._")
    for i, r in enumerate(top.itertuples(), start=1):
        have, miss, full = skills_vs_cv(r.title, r.description, r.url, cv_skills)
        salary = (f"{money(r.salary_min)} – {money(r.salary_max)}" if r.salary_min != r.salary_max
                  else money(r.salary_min))
        lines += [f"## {i}. {r.title} · {r.company}",
                  f"- {r.location} · {r.level} · posted {int(r.days_old) if pd.notna(r.days_old) else '?'} days ago"
                  f" · salary {salary} · match {r.score:.2f}",
                  f"- {skills_line(have, miss, full)}",
                  f"- Apply / read more: {r.url}", ""]
    lines += ["---", "Nothing was sent to any employer. Open the app (📄 Your CV) to adapt your CV and "
              "write the cover letter for the postings you like."]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# The reports are markdown. Email programs show markdown as raw text (# ** | …), so the email gets an HTML
# version too. Small converter for what our reports use: headings, bold, italic, links, lists, tables.
# ---------------------------------------------------------------------------
def _inline(text):
    import html
    import re
    t = html.escape(text, quote=False)
    t = re.sub(r"\[([^\]]+)\]\((https?://[^)\s]+)\)", r'<a href="\2">\1</a>', t)          # [label](url)
    t = re.sub(r"&lt;(https?://(?:(?!&gt;)\S)+)&gt;", r'<a href="\1">\1</a>', t)          # <url>
    t = re.sub(r"(?<![\"'>=])(https?://(?:(?!&gt;)[^\s<|)])+)", r'<a href="\1">\1</a>', t)  # bare url
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
    t = re.sub(r"(?<![\w*])_(.+?)_(?![\w*])", r"<i>\1</i>", t)
    t = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<i>\1</i>", t)
    t = re.sub(r"`([^`]+)`", r"<code>\1</code>", t)
    return t


def markdown_to_html(md):
    import re
    out, in_list, table = [], False, []

    def flush_table():
        rows = [[c.strip() for c in r.strip().strip("|").split("|")] for r in table
                if not re.fullmatch(r"\s*\|?[\s:|-]+\|?\s*", r)]
        if rows:
            head, *body = rows
            cell = 'style="border:1px solid #d0d7e2;padding:6px 8px;vertical-align:top;text-align:left"'
            out.append('<table style="border-collapse:collapse;font-size:14px;margin:8px 0">')
            out.append("<tr>" + "".join(f'<th {cell} bgcolor="#eef3fb">{_inline(c)}</th>' for c in head) + "</tr>")
            out.extend("<tr>" + "".join(f"<td {cell}>{_inline(c)}</td>" for c in r) + "</tr>" for r in body)
            out.append("</table>")
        table.clear()

    for line in md.splitlines():
        if line.lstrip().startswith("|"):
            table.append(line)
            continue
        if table:
            flush_table()
        if in_list and not line.lstrip().startswith(("- ", "* ")):
            out.append("</ul>")
            in_list = False
        stripped = line.strip()
        m = re.match(r"(#{1,4})\s+(.*)", stripped)
        if m:
            size = {1: 22, 2: 18, 3: 16, 4: 15}[len(m.group(1))]
            out.append(f'<p style="font-size:{size}px;font-weight:bold;margin:16px 0 6px">{_inline(m.group(2))}</p>')
        elif stripped.startswith(("- ", "* ")):
            if not in_list:
                out.append('<ul style="margin:4px 0 8px;padding-left:20px">')
                in_list = True
            out.append(f"<li>{_inline(stripped[2:])}</li>")
        elif stripped in ("---", "***"):
            out.append('<hr style="border:none;border-top:1px solid #d0d7e2">')
        elif stripped.startswith(">"):
            out.append(f'<p style="border-left:3px solid #f0a500;padding-left:8px;color:#555">'
                       f'{_inline(stripped.lstrip("> "))}</p>')
        elif stripped:
            out.append(f'<p style="margin:6px 0">{_inline(stripped)}</p>')
    if table:
        flush_table()
    if in_list:
        out.append("</ul>")
    return ('<div style="font-family:Arial,Helvetica,sans-serif;font-size:14px;color:#1f2937;max-width:900px">'
            + "\n".join(out) + "</div>")


PROFILE_FILE = ROOT / "data" / "agent_profile.json"   # written by the app (📄 Your CV → daily email)
PROFILE_CV = ROOT / "data" / "agent_cv.txt"           # the CV text saved with it (personal data: not in git)


def load_profile():
    """The daily-email settings saved from the app, or {} if there are none."""
    try:
        return json.loads(PROFILE_FILE.read_text(encoding="utf-8")) if PROFILE_FILE.exists() else {}
    except (ValueError, OSError):
        return {}


def send_email(subject, body, to=None):
    """Send the report by email. Tries Gmail's two doors: port 465 (SSL) and, if that is blocked or closed
    (antivirus mail shields and some networks do that), port 587 (STARTTLS). Never raises."""
    to_env, sender, password = (os.environ.get(k, "").strip() for k in ("EMAIL_TO", "EMAIL_FROM", "EMAIL_PASSWORD"))
    to = (to or to_env).strip()                          # the address saved in the app wins over EMAIL_TO
    password = password.replace(" ", "")                 # Gmail shows app passwords as 4 groups of 4 letters
    host = os.environ.get("EMAIL_SMTP", "smtp.gmail.com").strip().split(":")[0]
    if not (to and sender and password):
        return "email not configured (EMAIL_TO / EMAIL_FROM / EMAIL_PASSWORD in .env)"
    msg = EmailMessage()
    msg["Subject"], msg["From"], msg["To"] = subject, sender, to
    msg.set_content(body)                                   # plain text, for mail programs without HTML
    msg.add_alternative(markdown_to_html(body), subtype="html")
    errors = []
    for port in (465, 587):
        try:
            if port == 465:
                server = smtplib.SMTP_SSL(host, 465, timeout=30)
            else:
                server = smtplib.SMTP(host, 587, timeout=30)
                server.starttls()
            with server as s:
                s.login(sender, password)
                s.send_message(msg)
            return f"emailed to {to} (port {port})"
        except smtplib.SMTPAuthenticationError:
            return ("email failed: Gmail refused the login. Use an APP password (16 letters, "
                    "myaccount.google.com/apppasswords), not your normal password. The report is still saved")
        except (smtplib.SMTPException, OSError) as e:
            errors.append(f"port {port}: {type(e).__name__} {str(e)[:80]}")
    return "email failed (" + " | ".join(errors) + "). The report is still saved"


if __name__ == "__main__" and "--test-email" in sys.argv:      # quick check: python scripts/daily_matches.py --test-email
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env", override=True)
    print(send_email("Skillscope test email", "If you can read this, the daily agent can email you."))
    sys.exit(0)


# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description="Daily new job matches for one CV")
    p.add_argument("--cv", default=str(DEFAULT_CV), help="CV as PDF or .txt")
    p.add_argument("--level", default="Mid-Senior", choices=list(LEVEL_WINDOW))
    p.add_argument("--state", default="NY", help="two-letter US state, or '' for any state (remote counts too)")
    p.add_argument("--top", type=int, default=5, help="how many postings to report")
    p.add_argument("--any-salary", action="store_true", help="also postings without an employer-published salary")
    p.add_argument("--download", action="store_true", help="run scripts/adzuna_daily.py first")
    p.add_argument("--all", action="store_true", help="ignore the history: report the best, even if seen before")
    args = p.parse_args()

    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env", override=True)

    if args.download:
        print("Collecting new postings (adzuna_daily.py)…")
        subprocess.run([sys.executable, str(ROOT / "scripts" / "adzuna_daily.py")], check=False)

    pool = saved_postings()
    if pool.empty:
        print("No saved postings from the last 30 days. Run with --download first.")
        return

    from sentence_transformers import SentenceTransformer
    model, tok = SentenceTransformer(EMBED_MODEL), load_tokenizer()
    encode = lambda texts: model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)  # noqa: E731

    cv_text = read_cv(args.cv)
    cv_vec, _ = embed_cv(cv_text, encode, chunker=lambda t: chunk_text(t, tok))
    cv_skills = set(expand_skills(set(extract_skills(cv_text))))

    pool["score"] = embed_postings(pool, model) @ cv_vec
    pool = pool[pool["level"].isin(LEVEL_WINDOW[args.level])]
    if not args.any_salary:
        pool = pool[pool["salary_type"] == "posted"]
    if args.state:
        pool = pool[pool["state"].isin([args.state.upper(), "NO_STATE"])]   # NO_STATE = remote / US-wide
    n_pool = len(pool)

    seen = set(json.loads(SEEN_FILE.read_text())) if SEEN_FILE.exists() and not args.all else set()
    fresh = pool[~pool["adzuna_id"].astype(str).isin(seen)]
    top = (fresh.sort_values("score", ascending=False)
                .drop_duplicates("company").head(args.top).reset_index(drop=True))

    text = report(top, args, cv_skills, n_pool, len(fresh))
    OUT_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%d_%H%M")
    path, i = OUT_DIR / f"matches_{stamp}.md", 2
    while path.exists():                                   # never overwrite
        path, i = OUT_DIR / f"matches_{stamp}_{i}.md", i + 1
    path.write_text(text, encoding="utf-8")
    SEEN_FILE.write_text(json.dumps(sorted(seen | set(top["adzuna_id"].astype(str)))))

    print("\n" + text + "\n")
    print(f"Report saved to {path}")
    if len(top):
        print(send_email(f"Skillscope: {len(top)} new job matches", text))


if __name__ == "__main__":
    main()
