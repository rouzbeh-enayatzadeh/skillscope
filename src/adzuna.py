"""
Adzuna helpers for the app (Skillscope): live job search + saved postings.

- live_search():   ask the Adzuna API for postings published NOW (expired ones are not returned)
- load_saved():    every posting collected so far (daily script + live searches), recent data titles only
- level_from_title(), is_data_title(), state_from_area(): same rules as scripts/adzuna_daily.py

Live results are saved to data/raw/adzuna_live/ (one file per search, never overwritten).
They are kept apart from data/raw/adzuna/ on purpose: live searches also return postings
WITHOUT salary, and the daily pipeline / salary model only use postings with a salary.

Keys: ADZUNA_APP_ID and ADZUNA_APP_KEY in the project's .env file (never in the code).
Save this file as src/adzuna.py.
"""
import os
import re
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

URL = "https://api.adzuna.com/v1/api/jobs/us/search/{page}"

# Same title rules as scripts/adzuna_daily.py
DATA_AI = re.compile(
    r"data|analytics|business intelligence|\bbi\b|machine learning|\bml\b|mlops|"
    r"\bai\b|artificial intelligence|gen ?ai|generative|\bllm|\bnlp\b|computer vision|"
    r"applied scientist|deep learning", re.I)
NOT_DATA = re.compile(
    r"data entry|data center|administrative|recruiter|process analytical|"
    r"annotation|ai trainer|tutor", re.I)
LEVELS = [(name, re.compile(p, re.I)) for name, p in [
    ("Director+", r"\b(?:director|head of|vp|vice president|chief|executive)\b"),
    ("Intern", r"\bintern(?:ship)?\b"),
    ("Lead/Principal", r"\b(?:lead|principal|staff|distinguished|manager)\b"),
    ("Senior", r"\b(?:senior|sr\.?|iii|iv)\b"),
    ("Junior", r"\b(?:junior|jr\.?|entry|associate|graduate|i)\b"),
]]
STATE_NAMES = {
    "AL": "Alabama", "AK": "Alaska", "AZ": "Arizona", "AR": "Arkansas", "CA": "California", "CO": "Colorado",
    "CT": "Connecticut", "DE": "Delaware", "DC": "District of Columbia", "FL": "Florida", "GA": "Georgia",
    "HI": "Hawaii", "ID": "Idaho", "IL": "Illinois", "IN": "Indiana", "IA": "Iowa", "KS": "Kansas",
    "KY": "Kentucky", "LA": "Louisiana", "ME": "Maine", "MD": "Maryland", "MA": "Massachusetts",
    "MI": "Michigan", "MN": "Minnesota", "MS": "Mississippi", "MO": "Missouri", "MT": "Montana",
    "NE": "Nebraska", "NV": "Nevada", "NH": "New Hampshire", "NJ": "New Jersey", "NM": "New Mexico",
    "NY": "New York", "NC": "North Carolina", "ND": "North Dakota", "OH": "Ohio", "OK": "Oklahoma",
    "OR": "Oregon", "PA": "Pennsylvania", "RI": "Rhode Island", "SC": "South Carolina", "SD": "South Dakota",
    "TN": "Tennessee", "TX": "Texas", "UT": "Utah", "VT": "Vermont", "VA": "Virginia", "WA": "Washington",
    "WV": "West Virginia", "WI": "Wisconsin", "WY": "Wyoming",
}
NAME_TO_STATE = {v: k for k, v in STATE_NAMES.items()} | {"Washington, D.C.": "DC"}

# Search phrase per role (words must be in the title)
ROLE_QUERY = {
    "Data Analyst": "data analyst", "BI Analyst": "business intelligence", "Data Engineer": "data engineer",
    "Data Scientist": "data scientist", "ML/AI Engineer": "machine learning engineer",
    "Data Manager": "data manager",
}


def level_from_title(title):
    for name, pat in LEVELS:
        if pat.search(str(title)):
            return name
    return "Mid-Senior"


def is_data_title(title):
    t = str(title)
    return bool(DATA_AI.search(t)) and not NOT_DATA.search(t)


def state_from_area(area):
    parts = str(area).split(" / ")
    return NAME_TO_STATE.get(parts[1], "NO_STATE") if len(parts) > 1 else "NO_STATE"


def _flatten(job, query, source):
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
        "found_by": source,
    }


def live_search(project, query, state=None, pages=1, max_days_old=30):
    """Postings published now on Adzuna. Returns (DataFrame, error message or None).

    Uses `pages` API calls (50 postings each). Saves the results to data/raw/adzuna_live/.
    """
    load_dotenv(Path(project) / ".env", override=True)
    app_id, app_key = os.environ.get("ADZUNA_APP_ID"), os.environ.get("ADZUNA_APP_KEY")
    if not app_id or not app_key:
        return pd.DataFrame(), "ADZUNA_APP_ID / ADZUNA_APP_KEY not found in .env"

    rows = []
    for page in range(1, pages + 1):
        params = {
            "app_id": app_id, "app_key": app_key,
            "title_only": query,
            "what_exclude": "dataannotation annotation trainer tutor",
            "results_per_page": 50,
            "max_days_old": max_days_old,
            "content-type": "application/json",
        }
        if state and state in STATE_NAMES:
            params["where"] = STATE_NAMES[state]
        try:
            r = requests.get(URL.format(page=page), params=params, timeout=20)
        except requests.RequestException as e:
            return pd.DataFrame(rows), f"no connection to Adzuna ({type(e).__name__})"
        if r.status_code != 200 or not r.text.strip().startswith("{"):
            return pd.DataFrame(rows), f"Adzuna answered {r.status_code} (daily limit reached?)"
        results = r.json().get("results", [])
        rows += [_flatten(j, query, "live") for j in results]
        if len(results) < 50:
            break

    df = pd.DataFrame(rows)
    if len(df):
        folder = Path(project) / "data" / "raw" / "adzuna_live"
        folder.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
        path, i = folder / f"adzuna_live_{stamp}.csv", 2
        while path.exists():                                  # never overwrite
            path, i = folder / f"adzuna_live_{stamp}_{i}.csv", i + 1
        df.to_csv(path, index=False)
    return df, None


def saved_files(project):
    root = Path(project) / "data" / "raw"
    return sorted(list((root / "adzuna").glob("*.csv")) + list((root / "adzuna_live").glob("*.csv")))


def load_saved(files, max_days_old=30):
    """All saved postings (daily script + live searches): unique, data titles, published recently."""
    if not files:
        return pd.DataFrame()
    df = pd.concat([pd.read_csv(f, dtype={"adzuna_id": str}) for f in files], ignore_index=True)
    df = df.sort_values("collected_on").drop_duplicates("adzuna_id", keep="last")
    df = df[df["title"].map(is_data_title)]
    created = pd.to_datetime(df["created"], errors="coerce", utc=True)
    age = (pd.Timestamp(datetime.now(timezone.utc)) - created).dt.days
    df = df[age <= max_days_old].copy()
    df["found_by"] = "saved"
    return df.reset_index(drop=True)


def prepare(df):
    """Columns the app needs: level, state, days since posting, salary label."""
    df = df.copy()
    df["level"] = df["title"].map(level_from_title)
    df["state"] = df["area"].map(state_from_area)
    created = pd.to_datetime(df["created"], errors="coerce", utc=True)
    df["days_old"] = (pd.Timestamp(datetime.now(timezone.utc)) - created).dt.days
    pred = df["salary_is_predicted"].astype(str).str.replace(".0", "", regex=False)
    df["salary_type"] = "none"
    has = df["salary_min"].notna()
    df.loc[has & (pred == "0"), "salary_type"] = "posted"
    df.loc[has & (pred == "1"), "salary_type"] = "estimated"
    return df
