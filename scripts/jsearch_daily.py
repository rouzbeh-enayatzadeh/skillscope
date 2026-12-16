"""
Daily collection of data / AI job postings from JSearch (RapidAPI).

JSearch reads Google for Jobs, which gathers postings from LinkedIn, Indeed, Glassdoor,
ZipRecruiter, company pages... It is an official, paid-per-call API with a small FREE plan,
so this script is careful with calls: MAX_CALLS per run (default 10).

Before the first run
  1. Create a free account on rapidapi.com, search "JSearch", subscribe to the Basic (free) plan.
  2. Copy your key ("X-RapidAPI-Key") into the project's .env file (never into the code):
         RAPIDAPI_KEY=your_key_here

Run it from the project folder (like adzuna_daily.py):
    .venv\\Scripts\\python.exe scripts\\jsearch_daily.py

What it does
  - one call per search in QUERIES (10 postings each), postings of the last DATE_POSTED,
  - keeps data / AI titles in the US (same title rules as the Adzuna scripts),
  - keeps only postings it has NOT saved before (reads the earlier JSearch files),
  - saves ONE new file data/raw/jsearch/jsearch_raw_<date>_<time>.csv with the same columns
    as the Adzuna files (so the app and combine_files.py read it). Never overwrites.
"""
import os
import sys
import time
from datetime import date, datetime
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.adzuna import NAME_TO_STATE, STATE_NAMES, is_data_title  # noqa: E402

URL = "https://jsearch.p.rapidapi.com/search"
HOST = "jsearch.p.rapidapi.com"

# One API call per search. The free plan has a small monthly quota: keep this list short.
QUERIES = [
    "data analyst", "data engineer", "data scientist", "machine learning engineer",
    "ai engineer", "analytics engineer", "business intelligence analyst", "data manager",
    "mlops engineer", "head of data",
]
MAX_CALLS = 10          # hard limit per run (protects your free quota)
DATE_POSTED = "3days"   # all | today | 3days | week | month
PAUSE = 1.5             # seconds between calls
FOLDER = ROOT / "data" / "raw" / "jsearch"


def us_area(state, city):
    """('NY' or 'New York', 'Brooklyn') -> 'US / New York / Brooklyn'."""
    state = str(state or "").strip()
    name = STATE_NAMES.get(state.upper()) or (state if state in NAME_TO_STATE else None)
    if not name:
        return "US"
    return f"US / {name} / {city}" if city else f"US / {name}"


def yearly_salary(job):
    """Salary per year when the posting gives one (hourly is converted with 2,080 h/year)."""
    lo, hi = job.get("job_min_salary"), job.get("job_max_salary")
    period = str(job.get("job_salary_period") or "").upper()
    if not lo and not hi:
        return None, None
    lo, hi = lo or hi, hi or lo
    if period == "HOUR":
        lo, hi = lo * 2080, hi * 2080
    elif period == "MONTH":
        lo, hi = lo * 12, hi * 12
    elif period not in ("YEAR", ""):
        return None, None
    return (lo, hi) if 30_000 <= lo <= hi <= 1_000_000 else (None, None)


def flatten(job, query):
    lo, hi = yearly_salary(job)
    city, state = job.get("job_city"), job.get("job_state")
    location = ", ".join(x for x in [city, state] if x) or job.get("job_location") or "United States"
    employment = job.get("job_employment_type") or ", ".join(job.get("job_employment_types") or [])
    return {
        "adzuna_id": f"js-{job.get('job_id')}",              # unique id, never clashes with Adzuna ids
        "query": query,
        "title": job.get("job_title"),
        "company": job.get("employer_name"),
        "location": location,
        "area": us_area(state, city),
        "salary_min": lo, "salary_max": hi,
        "salary_is_predicted": 0 if lo else None,             # 0 = published in the posting
        "contract_type": None,
        "contract_time": str(employment).lower().replace("fulltime", "full_time") or None,
        "category": job.get("job_publisher"),                 # where it was published: LinkedIn, Indeed...
        "created": job.get("job_posted_at_datetime_utc"),
        "description": job.get("job_description"),
        "url": job.get("job_apply_link"),
        "collected_on": date.today().isoformat(),
        "found_by": "saved",
    }


def already_saved():
    ids = set()
    for f in FOLDER.glob("*.csv"):
        ids |= set(pd.read_csv(f, usecols=["adzuna_id"], dtype=str)["adzuna_id"])
    return ids


def main():
    load_dotenv(ROOT / ".env", override=True)
    key = os.environ.get("RAPIDAPI_KEY")
    if not key:
        print("RAPIDAPI_KEY not found in .env. Add the line RAPIDAPI_KEY=your_key and run again.")
        return
    headers = {"X-RapidAPI-Key": key, "X-RapidAPI-Host": HOST}

    seen = already_saved()
    rows, calls = [], 0
    for query in QUERIES:
        if calls >= MAX_CALLS:
            print(f"Stopped at MAX_CALLS = {MAX_CALLS} (protects your free quota).")
            break
        params = {"query": f"{query} jobs in USA", "page": 1, "num_pages": 1,
                  "country": "us", "date_posted": DATE_POSTED}
        try:
            r = requests.get(URL, headers=headers, params=params, timeout=40)
        except requests.RequestException as e:
            print(f"  {query:30s} no connection ({type(e).__name__})")
            break
        calls += 1
        if r.status_code == 429:
            print("  Quota or rate limit reached (429). Try again later or next month.")
            break
        if r.status_code in (401, 403):
            print(f"  {r.status_code}: check RAPIDAPI_KEY in .env and that you subscribed to JSearch.")
            break
        if r.status_code != 200:
            print(f"  {query:30s} JSearch answered {r.status_code}")
            continue
        jobs = r.json().get("data") or []
        country_ok = [j for j in jobs if str(j.get("job_country") or "US").upper() in ("US", "USA")]
        found = [flatten(j, query) for j in country_ok if is_data_title(j.get("job_title"))]
        new = [x for x in found if x["adzuna_id"] not in seen]
        seen |= {x["adzuna_id"] for x in new}
        rows += new
        print(f"  {query:30s} {len(jobs):2d} results, {len(found):2d} data/AI, {len(new):2d} new")
        time.sleep(PAUSE)

    print(f"\nAPI calls used in this run: {calls}")
    if not rows:
        print("No new postings. Nothing saved.")
        return
    df = pd.DataFrame(rows)
    FOLDER.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%d_%H%M")
    path, i = FOLDER / f"jsearch_raw_{stamp}.csv", 2
    while path.exists():                                  # never overwrite
        path, i = FOLDER / f"jsearch_raw_{stamp}_{i}.csv", i + 1
    df.to_csv(path, index=False)
    print(f"Saved {len(df)} new postings ({df['salary_min'].notna().sum()} with salary) to {path}")
    print("Published on:", df["category"].value_counts().head(6).to_dict())


if __name__ == "__main__":
    main()
