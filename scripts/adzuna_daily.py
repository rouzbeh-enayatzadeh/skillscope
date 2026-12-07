"""
Skillscope · Daily Adzuna pipeline
==================================
Run once a day (Windows Task Scheduler) during the collection period. Each run:

  1. Downloads NEW US data-job postings with salary from the Adzuna API
     (keeps everything collected before, skips postings already saved).
  2. Cleans the full raw file (reposts, non-data titles, implausible salaries,
     Adzuna-estimated salaries) and adds LinkedIn-style columns.
  3. Builds a model-ready feature table with the SAME columns as
     data/processed/salary_features.parquet (notebook 05), so the salary model
     can use it directly.
  4. Writes a log file per day in logs/.

Files (inside the project folder). NOTHING IS EVER OVERWRITTEN: every run writes
new files with a timestamp, and old files are kept as they are.
  data/raw/adzuna/adzuna_raw_<stamp>.csv              new postings downloaded in that run
  data/processed/adzuna/adzuna_clean_<stamp>.csv      all postings so far, cleaned
  data/processed/adzuna/adzuna_features_<stamp>.parquet   model-ready features (source = "adzuna")
  logs/adzuna_YYYY-MM-DD.log                          what happened each day
The salary model (notebook 05) reads the most recent adzuna_features_*.parquet.

Usage:
  python scripts/adzuna_daily.py                 # normal daily run
  python scripts/adzuna_daily.py --no-download   # only clean + features (no API calls)

First time: put the CSV files you already downloaded into data/raw/adzuna/ (any name ending
in .csv). They are read as they are and never modified.

Keys: ADZUNA_APP_ID and ADZUNA_APP_KEY in the project's .env file.
"""
import argparse
import hashlib
import json
import logging
import os
import re
import sys
import time
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
PROJECT = Path(__file__).resolve().parents[1]      # .../skillscope
sys.path.append(str(PROJECT))

START_DATE = date(2026, 11, 27)                    # first day of collection
DAYS = 10                                          # stop after this many days

RAW_DIR = PROJECT / "data" / "raw" / "adzuna"            # one file per run, never overwritten
PROC_DIR = PROJECT / "data" / "processed" / "adzuna"     # one clean + one features file per run
SALARY_META = PROJECT / "models" / "salary_meta.json"
LOG_DIR = PROJECT / "logs"
STAMP = datetime.now().strftime("%Y-%m-%d_%H%M")

URL = "https://api.adzuna.com/v1/api/jobs/us/search/{page}"
QUERIES = [
    "data scientist", "data engineer", "data analyst", "machine learning engineer",
    "ai engineer", "analytics engineer", "business intelligence analyst", "mlops engineer",
    "data manager", "analytics manager", "head of data",
]
PAGES_PER_QUERY = 10
MAX_DAYS_OLD = 14          # with sort_by=date, older pages were already collected on earlier days
MIN_SALARY, MAX_SALARY = 25_000, 500_000

STATES = {
    "Alabama": "AL", "Alaska": "AK", "Arizona": "AZ", "Arkansas": "AR", "California": "CA",
    "Colorado": "CO", "Connecticut": "CT", "Delaware": "DE", "Florida": "FL", "Georgia": "GA",
    "Hawaii": "HI", "Idaho": "ID", "Illinois": "IL", "Indiana": "IN", "Iowa": "IA",
    "Kansas": "KS", "Kentucky": "KY", "Louisiana": "LA", "Maine": "ME", "Maryland": "MD",
    "Massachusetts": "MA", "Michigan": "MI", "Minnesota": "MN", "Mississippi": "MS",
    "Missouri": "MO", "Montana": "MT", "Nebraska": "NE", "Nevada": "NV", "New Hampshire": "NH",
    "New Jersey": "NJ", "New Mexico": "NM", "New York": "NY", "North Carolina": "NC",
    "North Dakota": "ND", "Ohio": "OH", "Oklahoma": "OK", "Oregon": "OR", "Pennsylvania": "PA",
    "Rhode Island": "RI", "South Carolina": "SC", "South Dakota": "SD", "Tennessee": "TN",
    "Texas": "TX", "Utah": "UT", "Vermont": "VT", "Virginia": "VA", "Washington": "WA",
    "West Virginia": "WV", "Wisconsin": "WI", "Wyoming": "WY", "Washington, D.C.": "DC",
    "District of Columbia": "DC",
}
DATA_AI = re.compile(
    r"data|analytics|business intelligence|\bbi\b|machine learning|\bml\b|mlops|"
    r"\bai\b|artificial intelligence|gen ?ai|generative|\bllm|\bnlp\b|computer vision|"
    r"applied scientist|deep learning", re.I)
NOT_DATA = re.compile(
    r"data entry|data center|administrative|recruiter|process analytical|"
    r"annotation|ai trainer|tutor", re.I)
LEVELS = [  # same level names as the LinkedIn feature table
    ("Director+", r"\b(?:director|head of|vp|vice president|chief|executive)\b"),
    ("Intern", r"\bintern(?:ship)?\b"),
    ("Lead/Principal", r"\b(?:lead|principal|staff|distinguished|manager)\b"),
    ("Senior", r"\b(?:senior|sr\.?|iii|iv)\b"),
    ("Junior", r"\b(?:junior|jr\.?|entry|associate|graduate|i)\b"),
]
LEVELS = [(name, re.compile(p, re.I)) for name, p in LEVELS]

log = logging.getLogger("adzuna")


# ---------------------------------------------------------------------------
# 1. Download
# ---------------------------------------------------------------------------
def fetch(query, page, app_id, app_key):
    params = {
        "app_id": app_id,
        "app_key": app_key,
        "title_only": query,                                   # words must be in the title
        "what_exclude": "dataannotation annotation trainer tutor",
        "results_per_page": 50,
        "salary_include_unknown": 0,
        "sort_by": "date",                                     # newest first: page 1 = most recent postings
        "max_days_old": MAX_DAYS_OLD,                          # only postings of the last days
        "content-type": "application/json",
    }
    r = requests.get(URL.format(page=page), params=params, timeout=30)
    # When the daily limit is reached Adzuna may answer with an error page instead of JSON
    if r.status_code != 200 or not r.text.strip().startswith("{"):
        raise requests.HTTPError(f"API answered {r.status_code}: {r.text[:200]}")
    return r.json().get("results", [])


def flatten(job, query):
    location = job.get("location") or {}
    return {
        "adzuna_id": str(job.get("id")),
        "query": query,
        "title": job.get("title"),
        "company": (job.get("company") or {}).get("display_name"),
        "location": location.get("display_name"),
        "area": " / ".join(location.get("area", [])),
        "salary_min": job.get("salary_min"),
        "salary_max": job.get("salary_max"),
        "salary_is_predicted": job.get("salary_is_predicted"),
        "contract_type": job.get("contract_type"),
        "contract_time": job.get("contract_time"),
        "category": (job.get("category") or {}).get("label"),
        "created": job.get("created"),
        "description": job.get("description"),
        "url": job.get("redirect_url"),
        "collected_on": date.today().isoformat(),
    }


def new_path(folder, prefix, ext):
    """A file name that does not exist yet (never overwrite)."""
    folder.mkdir(parents=True, exist_ok=True)
    path, i = folder / f"{prefix}_{STAMP}.{ext}", 2
    while path.exists():
        path, i = folder / f"{prefix}_{STAMP}_{i}.{ext}", i + 1
    return path


def load_all_raw():
    """All postings collected so far = every raw file in data/raw/adzuna, without duplicates."""
    files = sorted(RAW_DIR.glob("*.csv")) if RAW_DIR.exists() else []
    if not files:
        return pd.DataFrame()
    raw = pd.concat([pd.read_csv(f, dtype={"adzuna_id": str}) for f in files], ignore_index=True)
    raw = raw.drop_duplicates("adzuna_id")
    log.info(f"{len(files)} raw files -> {len(raw)} unique postings collected so far")
    return raw


def download(day):
    load_dotenv(PROJECT / ".env", override=True)
    app_id, app_key = os.environ["ADZUNA_APP_ID"], os.environ["ADZUNA_APP_KEY"]

    existing = load_all_raw()
    seen = set(existing["adzuna_id"]) if len(existing) else set()

    # Rotate the query order every day, so hitting the daily limit early
    # does not always leave the same queries without new postings
    k = day % len(QUERIES)
    queries = QUERIES[k:] + QUERIES[:k]

    rows, calls = [], 0
    for query in queries:
        stop = False
        for page in range(1, PAGES_PER_QUERY + 1):
            try:
                results = fetch(query, page, app_id, app_key)
                calls += 1
            except requests.HTTPError as e:
                log.warning(f"{query} p{page}: {e} -> stopping today's download (daily limit?)")
                stop = True
                break
            if not results:
                break
            new = [flatten(j, query) for j in results if str(j.get("id")) not in seen]
            seen.update(str(j.get("id")) for j in results)
            rows += new
            log.info(f"{query} p{page}: +{len(new)} new")
            time.sleep(1)
            # Results are sorted by date: a page with nothing new means the next pages
            # (older postings) were collected before -> move to the next query, save API calls
            if not new:
                break
        if stop:
            break

    if rows:
        path = new_path(RAW_DIR, "adzuna_raw", "csv")
        pd.DataFrame(rows).to_csv(path, index=False)
        log.info(f"download: {calls} API calls, {len(rows)} new postings -> {path.name}")
    else:
        log.info(f"download: {calls} API calls, no new postings (no file written)")
    return pd.concat([existing, pd.DataFrame(rows)], ignore_index=True).drop_duplicates("adzuna_id")


# ---------------------------------------------------------------------------
# 2. Clean
# ---------------------------------------------------------------------------
def level_from_title(title):
    for name, pat in LEVELS:
        if pat.search(str(title)):
            return name
    return "Mid-Senior"


def work_type(row):
    if row["contract_type"] == "contract":
        return "Contract"
    if row["contract_time"] == "part_time":
        return "Part-time"
    if row["contract_time"] == "full_time" or row["contract_type"] == "permanent":
        return "Full-time"
    return "Unknown"


def clean(raw):
    df = raw.copy()
    n0 = len(df)
    df = df[df["salary_is_predicted"].astype(str) != "1"]            # employer salaries only
    df["salary"] = df[["salary_min", "salary_max"]].mean(axis=1)
    df = df.drop_duplicates(["company", "title", "description"])     # reposts in many cities
    df = df[df["title"].str.contains(DATA_AI, na=False) & ~df["title"].str.contains(NOT_DATA, na=False)]
    df = df[df["salary"].between(MIN_SALARY, MAX_SALARY)].copy()

    df["state"] = df["area"].str.split(" / ").str[1].map(STATES).fillna("NO_STATE")
    df["city"] = df["location"].str.split(",").str[0].str.strip()
    df["formatted_work_type"] = df.apply(work_type, axis=1)
    df["level"] = df["title"].map(level_from_title)
    text = df["title"].fillna("") + " " + df["description"].fillna("")
    df["remote"] = text.str.contains(r"\bremote\b", case=False).astype(int)
    df["industry"] = "Unknown"          # Adzuna category is not the LinkedIn industry
    df["log_company_size"] = np.nan    # not available in Adzuna
    df["log_salary"] = np.log(df["salary"])
    df["posted_date"] = pd.to_datetime(df["created"], errors="coerce").dt.date
    df["desc_group"] = df["description"].fillna("").str.lower().str.strip().map(
        lambda s: "adz_" + hashlib.md5(s.encode()).hexdigest()[:12])
    df["source"] = "adzuna"

    try:
        from src.roles import role_family
        df["role"] = df["title"].map(role_family)
    except ImportError:
        log.warning("src.roles not found: role left empty")
        df["role"] = "Other"
    # Same logic as LinkedIn: a posting is a data job when it gets a data role
    df["is_data_job"] = (df["role"] != "Other").astype(int)

    path = new_path(PROC_DIR, "adzuna_clean", "csv")
    df.to_csv(path, index=False)
    log.info(f"clean: {n0} raw -> {len(df)} clean postings -> {path.name} | roles: {df['role'].value_counts().to_dict()}")
    return df


# ---------------------------------------------------------------------------
# 3. Model-ready features (same columns as salary_features.parquet)
# ---------------------------------------------------------------------------
def build_features(df):
    try:
        from src.skills import extract_skills
    except ImportError:
        log.warning("src.skills not found: features not built")
        return None
    if not SALARY_META.exists():
        log.warning(f"{SALARY_META} not found: run notebook 05 first to save the model")
        return None

    meta = json.loads(SALARY_META.read_text())
    skills = df["description"].fillna("").map(lambda t: set(extract_skills(t)))

    feat = pd.DataFrame({
        "job_id": "adz_" + df["adzuna_id"].astype(str),
        "desc_group": df["desc_group"],
        "company_id": "adz_" + df["company"].fillna("unknown").str.lower(),
        "salary": df["salary"],
        "log_salary": df["log_salary"],
        "role": df["role"],
        "level": df["level"],
        "state": df["state"],
        "formatted_work_type": df["formatted_work_type"],
        "industry": df["industry"],
        "remote": df["remote"],
        "log_company_size": df["log_company_size"],
        "is_data_job": df["is_data_job"],
        "title": df["title"],
        "source": "adzuna",
    })
    for skill, col in zip(meta["skills"], meta["skill_cols"]):
        feat[col] = skills.map(lambda s, sk=skill: int(sk in s))

    path = new_path(PROC_DIR, "adzuna_features", "parquet")
    feat.to_parquet(path, index=False)
    avg = feat[meta["skill_cols"]].sum(axis=1).mean()
    log.info(f"features: {len(feat)} rows -> {path.name}, {len(meta['skill_cols'])} skill flags "
             f"(avg {avg:.1f} skills per posting; descriptions are 500-character snippets)")
    return feat


# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-download", action="store_true", help="only clean + build features")
    args = parser.parse_args()

    LOG_DIR.mkdir(exist_ok=True)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.FileHandler(LOG_DIR / f"adzuna_{date.today()}.log", encoding="utf-8"),
                  logging.StreamHandler()])

    day = (date.today() - START_DATE).days + 1
    if not args.no_download and day > DAYS:
        log.info(f"collection period finished ({DAYS} days from {START_DATE}); nothing to do. "
                 "Delete the scheduled task or change START_DATE / DAYS.")
        return
    log.info(f"===== Adzuna run {datetime.now():%Y-%m-%d %H:%M} (day {day} of {DAYS}) =====")

    if args.no_download:
        raw = load_all_raw()
    else:
        raw = download(day)
    df = clean(raw)
    build_features(df)
    log.info("done")


if __name__ == "__main__":
    main()
