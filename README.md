# SkillScope

What data & AI jobs really ask for, and what they pay: skill extraction, salary prediction and CV matching on job postings.

## What it does

- **Skill demand per role**: a dictionary of 88 skills (with rules for tricky words such as R, Go and Excel) extracts skills from job descriptions. Evaluated against independent labels: precision 0.94, recall 0.97.
- **Salary model**: CatBoost on log(salary) with role, seniority, state, industry, company size, title text and skills. Gives a P10 / P50 / P90 range, calibrated with split conformal prediction, and SHAP explanations.
- **CV matching**: job descriptions are chunked and embedded (all-MiniLM-L6-v2). A CV is matched to the posting chunks, filtered by seniority, diversified, and compared on skills to show what is missing.
- **Streamlit app** (`app/app.py`): salary estimate, CV matching with skill gap, and market overview.

## Key results

| Topic | Result |
|---|---|
| Data / AI postings (LinkedIn 2023–24) | 2,874 (2.3% of all), 958 with a salary |
| Median salary by role | ML/AI Engineer 182k > Data Scientist 162k > Data Engineer 144k > BI Analyst 122k > Data Analyst 110k |
| Salary model, data jobs (test) | median error 23.9k vs 27.6k for a group-median baseline, R² (log) 0.57 vs 0.41 |
| Salary ranges P10–P90 (test) | conformal calibration: coverage 71% → 81% (data jobs 61% → 75%), target 80% |
| Job profiles (embeddings + K-Means, notebook 07) | 7 profiles; Data Engineer hides 3 sub-profiles, Data Scientist has none of its own; ≈ 1% of title-based role labels are wrong |
| Job agent (notebook 08) | rules in code always held, rules only in the prompt broke; an LLM-as-judge flags cover-letter claims the CV does not support |
| Skills linked to higher pay (data jobs) | machine learning +9.9%, python +7.1%, deep learning +6.0%, aws +3.5%; excel −3.7% |

## Data

- Main dataset: [LinkedIn Job Postings (2023-2024)](https://www.kaggle.com/datasets/arshkon/linkedin-job-postings) by arshkon, license CC BY-SA 4.0.
- Second dataset: [Data Analyst Job Postings (Google search)](https://www.kaggle.com/datasets/lukebarousse/data-analyst-job-postings-google-search) by Luke Barousse, license Apache 2.0. Collection stopped in April 2025. Used only to check selection bias and to evaluate the skill extraction, not for training.
- Optional: 2026 US data-job postings from the official [Adzuna API](https://developer.adzuna.com/) (`notebooks/06_adzuna_collect.ipynb`, `scripts/adzuna_daily.py`). Needs a free API key. The saved salary model does not use it (no measurable gain, see notebook 05).

## Setup

Needs a Kaggle API token in `~/.kaggle/access_token`.

    uv venv && source .venv/bin/activate
    uv pip install -r requirements.txt
    kaggle datasets download -d arshkon/linkedin-job-postings -p data/raw/linkedin --unzip
    kaggle datasets download -d lukebarousse/data-analyst-job-postings-google-search -p data/raw/gsearch --unzip

Then run the notebooks in order (01 → 05). They write the processed data to `data/processed/` and the salary models to `models/`. The `data/` folder is gitignored and never committed.

Run the app:

    streamlit run app/app.py

Optional keys go in a `.env` file in the project folder (gitignored, never commit it):

    ADZUNA_APP_ID=...        # notebook 06, live job search in the app
    ADZUNA_APP_KEY=...
    LLM_PROVIDER=groq        # notebook 08 and the application drafts in the app
    GROQ_API_KEY=...
    RAPIDAPI_KEY=...         # optional: scripts/jsearch_daily.py
    EMAIL_FROM=...           # daily job agent: Gmail address that sends the report
    EMAIL_PASSWORD=...       # a Gmail app password (16 letters), not your normal password
    EMAIL_SMTP=smtp.gmail.com

### The [Jobs API](https://thejobsapi.com/) (optional)

**Try with free sample jobs** using `python scripts/thejobsapi_daily.py`. The script previews data and AI
roles from a shared sample of 500 US jobs refreshed daily at midnight UTC. It uses no account or key
and saves nothing. Some days there may be no matching titles.

**Connect your account** by setting `THEJOBSAPI_KEY` in `.env` and running
`python scripts/thejobsapi_daily.py --account`. Full search has a free 14-day trial, then requires a
subscription. Each run uses up to five requests and 100 US postings first seen in the last 24 hours.
New matches go to `data/raw/thejobsapi/` for CV matching. The market analysis and daily emails stay unchanged.

### Daily job agent (optional)

`scripts/daily_agent.py` collects new Adzuna postings, lets the LLM agent pick the best ones for a CV
(the code checks that every recommended posting is real and new), compares skills with the CV and
emails the report. It never applies to jobs. Reports and the CV saved by the app stay local (gitignored).

    python scripts/daily_agent.py --test      # one run now, with the sample CV in examples/

Schedule it once a day: on Windows with `run_daily_agent.bat` in Task Scheduler, on macOS / Linux with cron
(`crontab -e`, e.g. `0 8 * * * cd /path/to/skillscope && .venv/bin/python scripts/daily_agent.py`).

## Project structure

| Path | Content |
|---|---|
| `notebooks/01_eda_linkedin.ipynb` | Cleaning, salaries, data / AI filter, roles, seniority, description length |
| `notebooks/02_eda_gsearch.ipynb` | Second dataset, selection bias between the two sources |
| `notebooks/03_skill_extraction.ipynb` | Skill dictionary, skill profile per role, evaluation |
| `notebooks/04_embeddings.ipynb` | Chunking, embeddings, sanity checks, CV matching, skill gap |
| `notebooks/05_salary_model.ipynb` | Baselines, CatBoost, ranges with conformal calibration, SHAP, learning curve, saved models |
| `notebooks/06_adzuna_collect.ipynb` | Optional: Adzuna API collection |
| `notebooks/07_job_clusters.ipynb` | Job profiles (clustering) and role label check |
| `notebooks/08_job_agent.ipynb` | LLM job search agent and application drafts |
| `scripts/` | Adzuna collection (`adzuna_daily.py`), daily job agent with email report (`daily_agent.py`, `daily_matches.py`), optional JSearch collection (`jsearch_daily.py`, needs `RAPIDAPI_KEY`) |
| `examples/` | Fictional sample CVs for the notebooks, the app and the daily agent |
| `src/` | Shared code: roles, skills, chunking, matching, salary model, Adzuna, LLM agent |
| `models/` | Saved salary models used by the app |
| `app/app.py` | Streamlit app |

## Limitations

- Salaries come only from postings that state pay: 44% of the LinkedIn data-job salaries are from CA, NY and WA (pay transparency laws), so the model reflects high-cost markets more than others.
- LinkedIn data is from 2023–24, so salary estimates are likely conservative for 2026.
- Salary ranges are calibrated on average (81% coverage), but data jobs reach only about 75%: the model underestimates high-paying data jobs (17% of real salaries above P90). Next: cross-conformal with separate lower / upper corrections.
- Skill extraction finds explicit mentions only ("classified reviews with sentence embeddings" is not detected as NLP).
