"""Preview US data/AI jobs, or run with --account to save new postings for the app."""
import argparse
import os
import sys
from datetime import date, datetime
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.jsearch_daily import us_area  # noqa: E402
from src.adzuna import is_data_title  # noqa: E402

FOLDER = ROOT / "data" / "raw" / "thejobsapi"
BASE = "https://api.thejobsapi.com/v1"
TITLE = 'data OR analytics OR "business intelligence" OR "machine learning" OR AI OR ML OR MLOps OR LLM OR NLP'


def flatten(job):
    if not isinstance(job, dict) or job.get("country", "US") != "US":
        return
    url = job.get("apply_url") or job.get("url")
    if type(job.get("id")) is not int or not isinstance(job.get("posted_at"), str):
        return
    if not isinstance(job.get("title"), str) or not is_data_title(job["title"]):
        return
    if not isinstance(url, str) or not url.startswith(("https://", "http://")):
        return
    if not isinstance(job.get("locations"), list):
        return
    loc = next((x for x in job["locations"] if isinstance(x, dict) and x.get("country") == "US"), None)
    if not loc:
        return
    posted = pd.to_datetime(job["posted_at"], utc=True, errors="coerce")
    if pd.isna(posted):
        return
    pay = job.get("salary") or {}
    lo = hi = label = None
    if isinstance(pay, dict) and pay.get("currency") == "USD" and pay.get("period") in ("YEAR", "WEEK"):
        low, high = pay.get("min"), pay.get("max")
        # Only complete annual ranges belong in the market statistics.
        if isinstance(high, (int, float)) and high > 0:
            if not low:
                label = f"Up to ${high:,} per {pay['period'].lower()}"
            elif isinstance(low, (int, float)) and 0 < low <= high:
                if pay["period"] == "YEAR":
                    lo, hi = low, high
                else:
                    label = f"${low:,} – ${high:,} per week" if low != high else f"${low:,} per week"
        elif isinstance(low, (int, float)) and low > 0:
            label = f"From ${low:,} per {pay['period'].lower()}"
    return {
        "adzuna_id": f"tja-{job['id']}", "query": TITLE, "title": job["title"],
        "company": job.get("organization"), "location": loc.get("label") or "United States",
        "area": us_area(loc.get("state"), loc.get("city")),
        "posted_pay": label,
        "salary_min": lo, "salary_max": hi, "salary_is_predicted": 0 if lo else None,
        "contract_type": None, "contract_time": None, "category": job.get("source"),
        "created": posted.strftime("%Y-%m-%dT%H:%M:%SZ"), "description": job.get("description_text"),
        "url": url, "collected_on": date.today().isoformat(), "found_by": "saved",
    }


def collect(key=None):
    url = BASE + ("/jobs" if key else "/demo/jobs")
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    params = {"country": "US", "description": "text", "title": TITLE, "window": "24h"} if key else {}
    remaining = 100 if key else 500
    rows, cursors = {}, set()
    for _ in range(5):
        params["limit"] = min(100, remaining)
        try:
            response = requests.get(url, params=dict(params), headers=headers, timeout=20, allow_redirects=False)
            if response.status_code == 429:
                problem = response.json() if response.content else {}
                if isinstance(problem, dict) and problem.get("quota_exceeded"):
                    raise SystemExit("HTTP 429: account allowance exhausted. No files saved.")
                delay = response.headers.get("Retry-After", "")
                wait = f"in {delay} seconds" if isinstance(delay, str) and delay.isdecimal() else "later"
                raise SystemExit(f"HTTP 429: rate limited. Try again {wait}. No files saved.")
            if response.status_code != 200:
                raise SystemExit(f"The Jobs API returned HTTP {response.status_code}. No files saved.")
            page = response.json()
        except (requests.RequestException, ValueError):
            raise SystemExit("Could not read The Jobs API response. No files saved.") from None
        if not isinstance(page, dict) or not isinstance(page.get("jobs"), list):
            raise SystemExit("Expected a jobs list. No files saved.")
        if not key and not cursors and isinstance(page.get("sample"), dict):
            size = page["sample"].get("size")
            if isinstance(size, int) and size > 0:
                remaining = min(remaining, size)
        jobs = page["jobs"][:min(remaining, params["limit"])]
        for job in jobs:
            row = flatten(job)
            if row:
                rows[row["adzuna_id"]] = row
        remaining -= len(jobs)
        cursor = page.get("next_cursor")
        if not remaining or not isinstance(cursor, str) or not cursor or cursor in cursors:
            break
        cursors.add(cursor)
        params["cursor"] = cursor
    return list(rows.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--account", action="store_true", help="Use THEJOBSAPI_KEY and save new matches")
    if not parser.parse_args().account:
        rows = collect()
        print(f"{len(rows)} data/AI matches in the free US sample. Nothing saved.")
        for row in rows[:5]:
            print(row["title"], row["company"], row["url"], sep=" | ")
        return
    load_dotenv(ROOT / ".env")
    key = os.getenv("THEJOBSAPI_KEY", "").strip()
    if not key:
        raise SystemExit("Set THEJOBSAPI_KEY to use --account.")
    seen = set()
    for path in FOLDER.glob("*.csv"):
        seen.update(pd.read_csv(path, usecols=["adzuna_id"], dtype=str)["adzuna_id"])
    rows = [r for r in collect(key) if r["adzuna_id"] not in seen]
    if not rows:
        print("No new postings. Nothing saved.")
        return
    FOLDER.mkdir(parents=True, exist_ok=True)
    path = FOLDER / f"thejobsapi_raw_{datetime.now():%Y-%m-%d_%H%M%S_%f}.csv"
    pd.DataFrame(rows).to_csv(path, index=False, mode="x")
    print(f"Saved {len(rows)} new postings to {path}")


if __name__ == "__main__":
    main()
