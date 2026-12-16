"""
Skillscope – Streamlit app

Run from the project folder (skillscope/):
    streamlit run app/app.py

Tabs
1. Salary      – salary range for a profile, why (SHAP), and "what if I learn X?"
2. Your CV     – upload or paste a CV -> best matching postings, skill gap, your salary range
3. Market      – skills per role, salary per role, job profiles (clusters from notebook 07)

Everything heavy (models, embeddings, skills per posting) is loaded once and cached.
"""
import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]          # the skillscope folder
sys.path.insert(0, str(ROOT))

import src.adzuna as adzuna                           # noqa: E402
from src.chunking import chunk_text, load_tokenizer   # noqa: E402
from src.matching import LEVEL_WINDOW, diversify, embed_cv, rank_postings, skill_gap  # noqa: E402
from src.roles import role_family                     # noqa: E402
from src.salary import SalaryPredictor                # noqa: E402
from src.skills import expand_skills, extract_skills  # noqa: E402
from src.fetch_posting import fetch_description  # noqa: E402
from src.job_agent import ats_check, split_cv_and_changes, write_application, write_tailored_cv  # noqa: E402

DATA = ROOT / "data" / "processed"
MODELS = ROOT / "models"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"   # same model as notebook 04

ROLES = ["Data Analyst", "BI Analyst", "Data Engineer", "Data Scientist", "ML/AI Engineer", "Data Manager"]
LEVELS = ["Intern", "Junior", "Mid-Senior", "Senior", "Lead/Principal", "Director+"]
WORK_TYPES = ["Full-time", "Contract", "Part-time", "Temporary", "Internship"]
STATES = ["NO_STATE", "AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "DC", "FL", "GA", "HI", "ID", "IL", "IN",
          "IA", "KS", "KY", "LA", "ME", "MD", "MA", "MI", "MN", "MS", "MO", "MT", "NE", "NV", "NH", "NJ", "NM",
          "NY", "NC", "ND", "OH", "OK", "OR", "PA", "RI", "SC", "SD", "TN", "TX", "UT", "VT", "VA", "WA", "WV",
          "WI", "WY"]
STATE_LABEL = {"NO_STATE": "Not specified / remote"}

st.set_page_config(page_title="Skillscope", page_icon="📊", layout="wide")


# ----------------------------------------------------------------------------
# Loading (cached: runs once per session, not on every click)
# ----------------------------------------------------------------------------
@st.cache_resource
def load_predictor():
    return SalaryPredictor(MODELS)


def fill_description(job_id, url):
    """Button callback: read the posting page and put the text in the description box."""
    text, info = fetch_description(url)
    if text:
        st.session_state[f"desc_{job_id}"] = text
        st.session_state[f"fetchmsg_{job_id}"] = (True, f"Read {len(text):,} characters from {info}. "
                                                         "Check it and edit if needed.")
    else:
        st.session_state[f"fetchmsg_{job_id}"] = (False, f"Could not read it: {info}. Open the posting "
                                                          "and paste the description here.")


def file_downloads(c_pdf, c_word, c_text, content, name, job_id, is_markdown):
    """PDF, Word and text download buttons for the adapted CV or the cover letter."""
    kind = "cv" if is_markdown else "letter"
    try:
        from src.cv_export import markdown_to_pdf, text_to_pdf
        c_pdf.download_button("⬇️ PDF", (markdown_to_pdf if is_markdown else text_to_pdf)(content),
                              file_name=f"{name}.pdf", mime="application/pdf",
                              key=f"pdf_{kind}_{job_id}", type="primary", width="stretch")
    except ImportError:
        c_pdf.caption("For PDF: .venv\\Scripts\\python.exe -m pip install fpdf2")
    try:
        from src.cv_export import markdown_to_docx, text_to_docx
        c_word.download_button("⬇️ Word", (markdown_to_docx if is_markdown else text_to_docx)(content),
                               file_name=f"{name}.docx", key=f"docx_{kind}_{job_id}", width="stretch",
                               mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document")
    except ImportError:
        c_word.caption("For Word: .venv\\Scripts\\python.exe -m pip install python-docx")
    c_text.download_button("⬇️ Text", content, file_name=f"{name}.{'md' if is_markdown else 'txt'}",
                           key=f"txt_{kind}_{job_id}", width="stretch")


@st.cache_resource
def load_llm():
    """Chat model from src/llm_config.py (Groq by default, see LLM_PROVIDER in .env)."""
    from src.llm_config import create_chat_model
    return create_chat_model(max_tokens=3000, reasoning_effort="low")


@st.cache_resource
def load_embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBED_MODEL), load_tokenizer()


@st.cache_resource   # cache_resource: one shared copy in memory (cache_data copies the arrays on every call)
def load_index():
    """Posting metadata, chunk texts and the vectors saved by notebook 04."""
    jobs_meta = pd.read_parquet(DATA / "jobs_meta.parquet")
    job_emb = np.load(DATA / "job_embeddings.npy", mmap_mode="r")
    chunks = pd.read_parquet(DATA / "chunks.parquet")
    chunk_emb = np.load(DATA / "chunk_embeddings.npy", mmap_mode="r")
    return jobs_meta, job_emb, chunks, chunk_emb


@st.cache_resource
def load_job_skills():
    """Skills per posting: raw dictionary matches (market view) and expanded with the hierarchy (skill gap)."""
    desc = (pd.read_parquet(DATA / "linkedin_data_jobs.parquet", columns=["job_id", "description"])
              .drop_duplicates("job_id").set_index("job_id")["description"].fillna(""))
    raw = {jid: set(extract_skills(d)) for jid, d in desc.items()}
    expanded = {jid: set(expand_skills(s)) for jid, s in raw.items()}
    return raw, expanded


@st.cache_resource
def load_clusters():
    path = DATA / "job_clusters.parquet"
    return pd.read_parquet(path) if path.exists() else None


EMB_CACHE = DATA / "adzuna" / "open_jobs_embeddings_cache.npz"   # vectors of postings already embedded


def embed_postings(df):
    """Vectors for Adzuna postings. Each posting is embedded only once and kept in EMB_CACHE,
    so the app does not re-embed thousands of postings at every start."""
    if df.empty:
        return np.zeros((0, 384), dtype=np.float32)
    cache = {}
    if EMB_CACHE.exists():
        z = np.load(EMB_CACHE)
        cache = dict(zip(z["ids"].tolist(), z["emb"]))
    ids = df["adzuna_id"].astype(str).tolist()
    missing = [i for i in dict.fromkeys(ids) if i not in cache]
    if missing:
        model, _ = load_embedder()
        sub = df.drop_duplicates("adzuna_id").set_index("adzuna_id").loc[missing]
        texts = (sub["title"].fillna("") + ". " + sub["description"].fillna("")).tolist()
        vecs = model.encode(texts, batch_size=64, normalize_embeddings=True, convert_to_numpy=True)
        cache.update(zip(missing, vecs.astype(np.float32)))
        EMB_CACHE.parent.mkdir(parents=True, exist_ok=True)
        np.savez(EMB_CACHE, ids=np.array(list(cache.keys())), emb=np.stack(list(cache.values())))
    return np.stack([cache[i] for i in ids])


@st.cache_resource(show_spinner="Preparing saved Adzuna postings (the first time this can take a few minutes)…")
def load_saved_jobs(file_key):
    """Postings saved by the daily script, published in the last 30 days. file_key changes when files change."""
    df = adzuna.load_saved([Path(f) for f, _ in file_key])
    if df.empty:
        return df, np.zeros((0, 384), dtype=np.float32)
    df = adzuna.prepare(df)
    df["role"] = df["title"].map(role_family)
    return df, embed_postings(df)


@st.cache_data(ttl=3600, show_spinner="Searching Adzuna for postings published now…")
def live_jobs(query, state):
    """One live API search (cached 1 hour: repeating it does not use API calls)."""
    df, err = adzuna.live_search(ROOT, query, state)
    if not df.empty:
        df = df[df["title"].map(adzuna.is_data_title)]
        df = adzuna.prepare(df)
        df["role"] = df["title"].map(role_family)
    return df.reset_index(drop=True), err


# ----------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------
def money(x):
    return f"${x / 1000:,.0f}k"


def pretty_feature(name):
    names = {"title (text)": "Job title (words)", "level": "Seniority level", "state": "State", "role": "Role",
             "industry": "Industry (unknown)", "formatted_work_type": "Work type", "remote": "Remote",
             "log_company_size": "Company size (unknown)", "is_data_job": "Data job", "source": "Data source"}
    if name.startswith("skill_"):
        return "Skill: " + name.removeprefix("skill_").replace("_", " ")
    return names.get(name, name)


def effect_chart(series, title):
    """Horizontal bar chart of % effects (green up, red down)."""
    df = series.rename("effect").reset_index().rename(columns={"index": "feature"})
    df["direction"] = np.where(df["effect"] >= 0, "raises salary", "lowers salary")
    return (alt.Chart(df, title=title)
              .mark_bar()
              .encode(x=alt.X("effect:Q", title="% effect on the predicted median"),
                      y=alt.Y("feature:N", sort=None, title=None, axis=alt.Axis(labelOverlap=False, labelLimit=260)),
                      color=alt.Color("direction:N", legend=None,
                                      scale=alt.Scale(domain=["raises salary", "lowers salary"],
                                                      range=["#2e7d32", "#c62828"])),
                      tooltip=["feature", alt.Tooltip("effect:Q", format="+.1f")])
              .properties(height=alt.Step(26)))


@st.cache_data
def what_if(profile_key):
    """Predicted median salary gain for adding each skill the model knows and the profile lacks."""
    profile = dict(profile_key)
    profile["skills"] = list(profile["skills"])
    predictor = load_predictor()
    base = predictor.predict_range(profile)["p50"]
    rows = []
    for skill in predictor.meta["skills"]:
        if skill in profile["skills"]:
            continue
        p = predictor.predict_range({**profile, "skills": profile["skills"] + [skill]})["p50"]
        rows.append({"skill": skill, "gain_usd": p - base, "gain_pct": (p / base - 1) * 100})
    return base, pd.DataFrame(rows).sort_values("gain_usd", ascending=False)


def profile_key(profile):
    """Hashable version of a profile dict (for st.cache_data)."""
    return tuple(sorted({**profile, "skills": tuple(sorted(profile["skills"]))}.items()))


def show_range(r, label="Estimated yearly salary"):
    st.markdown(f"**{label}**")
    c1, c2, c3 = st.columns(3)
    c1.metric("Low (P10)", money(r["p10"]))
    c2.metric("Typical (median)", money(r["p50"]))
    c3.metric("High (P90)", money(r["p90"]))


def read_cv(uploaded):
    if uploaded.name.lower().endswith(".pdf"):
        from pypdf import PdfReader
        return "\n".join(page.extract_text() or "" for page in PdfReader(uploaded).pages)
    return uploaded.read().decode("utf-8", errors="ignore")


# ----------------------------------------------------------------------------
# Page
# ----------------------------------------------------------------------------
st.title("📊 Skillscope")
st.caption("What the US data job market asks for, what it pays, and where your profile fits.")

with st.sidebar:
    st.header("About the data")
    st.markdown(
        "- **LinkedIn 2023–24**: 2,874 US data / AI postings (skills, matching) and 35,910 postings with "
        "salary (all jobs, to train the salary model).\n"
        "- **Adzuna API 2026**: about 1,100 data postings with an employer-published salary.\n"
        "- Salary model: CatBoost on log(salary). Typical error on data jobs ≈ **22k** (median), "
        "the P10–P90 range is calibrated on unseen postings: it contains the real salary for about "
        "**8 in 10** postings (about 3 in 4 for data jobs).\n"
        "- Skill effects are **associations** learned from postings, not guarantees."
    )

try:
    predictor = load_predictor()
except Exception as e:  # models missing -> clear message instead of a stack trace
    st.error(f"Could not load the salary model from {MODELS}. Run notebook 05 first.\n\n{e}")
    st.stop()
MODEL_SKILLS = predictor.meta["skills"]

tab_salary, tab_cv, tab_market = st.tabs(["💰 Salary", "📄 Your CV", "📈 Market"])

# ============================================================================
# Tab 1 – Salary estimator
# ============================================================================
with tab_salary:
    left, right = st.columns([1, 2], gap="large")

    with left:
        st.subheader("Your profile")
        title = st.text_input("Job title", "Data Scientist")
        guess = role_family(title)
        role = st.selectbox("Role", ROLES, index=ROLES.index(guess) if guess in ROLES else 0,
                            help="Suggested from the title with the same rules as the notebooks.")
        level = st.selectbox("Seniority", LEVELS, index=2)
        state = st.selectbox("State", STATES, index=STATES.index("CA"),
                             format_func=lambda s: STATE_LABEL.get(s, s))
        work_type = st.selectbox("Work type", WORK_TYPES)
        remote = st.checkbox("Remote")
        skills = st.multiselect("Skills", MODEL_SKILLS,
                                default=[s for s in ["python", "sql", "machine learning"] if s in MODEL_SKILLS])

    profile = {"title": title, "role": role, "level": level, "state": state, "work_type": work_type,
               "remote": int(remote), "skills": skills}

    with right:
        show_range(predictor.predict_range(profile))
        st.caption("Calibrated range: about 8 in 10 real salaries of similar postings fall between P10 and P90 "
                   "(about 3 in 4 for data jobs, where high salaries are often underestimated).")

        st.markdown("#### Why this salary?")
        contrib = predictor.explain(profile, top=8)
        contrib.index = [pretty_feature(c) for c in contrib.index]
        st.altair_chart(effect_chart(contrib, "Top factors (SHAP)"), width="stretch")
        st.caption("Each bar is how much one feature moves the predicted median compared with an average posting. "
                   "'Unknown' features (industry, company size) are things a profile cannot tell.")

        st.markdown("#### What if I learn…?")
        base, gains = what_if(profile_key(profile))
        top = gains.head(10).set_index("skill")["gain_pct"]
        top.index = [f"+ {s}" for s in top.index]
        st.altair_chart(effect_chart(top, f"Predicted median with one more skill (now {money(base)})"),
                        width="stretch")
        st.caption("The model re-predicts your salary with each extra skill. Associations, not promises: "
                   "a skill can stand for a type of company or job.")

# ============================================================================
# Tab 2 – Your CV
# ============================================================================
with tab_cv:
    st.subheader("Upload or paste your CV")
    c1, c2 = st.columns([2, 1], gap="large")
    with c1:
        uploaded = st.file_uploader("CV as PDF or TXT", type=["pdf", "txt"])
        pasted = st.text_area("…or paste the text", height=150,
                              placeholder="Junior Data Scientist. Python, pandas, SQL, scikit-learn, Tableau…")
    with c2:
        cv_level = st.selectbox("Your level", LEVELS, index=1, key="cv_level")
        cv_state = st.selectbox("Your state", STATES, key="cv_state", format_func=lambda s: STATE_LABEL.get(s, s))
        role_filter = st.multiselect("Only these roles (optional)", ROLES, key="cv_roles")
        only_posted = st.checkbox("Only postings with a published salary", value=True,
                                  help="Hide postings without salary or with a salary estimated by Adzuna.")
        use_live = st.checkbox("Search live on Adzuna", value=True,
                               help="One API call per search (50 postings published now). Results are cached "
                                    "for 1 hour and saved to data/raw/adzuna_live/.")

    cv_text = read_cv(uploaded) if uploaded else pasted
    if not cv_text or len(cv_text.split()) < 15:
        st.info("Add a CV (at least a few lines) to see matching jobs.")
    else:
        with st.spinner("Reading your CV…"):
            model, tok = load_embedder()
            encode = lambda texts: model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)  # noqa: E731
            cv_vec, n_chunks = embed_cv(cv_text, encode, chunker=lambda t: chunk_text(t, tok))

            jobs_meta, job_emb, chunks, chunk_emb = load_index()
            job_pos = {jid: i for i, jid in enumerate(jobs_meta["job_id"])}
            ranked = rank_postings(cv_vec, chunks, chunk_emb, jobs_meta)
            levels = LEVEL_WINDOW[cv_level]
            top10 = diversify(ranked, job_emb, job_pos, n=10, levels=levels, roles=role_filter)
            top30 = diversify(ranked, job_emb, job_pos, n=30, levels=levels, roles=role_filter)

            raw_skills, exp_skills = load_job_skills()
            cv_skills_raw = set(extract_skills(cv_text))
            cv_skills = set(expand_skills(cv_skills_raw))
            gap, _ = skill_gap(top30, cv_skills, exp_skills)

        if top10.empty:
            st.warning("No postings match these filters. Try another level or remove the role filter.")

        else:
            # --- Your profile in numbers ---------------------------------------------------
            st.markdown("### Your profile")
            p1, p2 = st.columns([1, 2], gap="large")
            with p1:
                st.markdown("**Skills found in your CV**")
                st.write(", ".join(sorted(cv_skills_raw)) or "none from our dictionary")
                target = top10["role"].mode().iloc[0] if top10["role"].ne("Other").any() else "Data Analyst"
                target = st.selectbox("Target role", ROLES, index=ROLES.index(target) if target in ROLES else 0,
                                      help="Suggested: the most common role among your best matches.")
            with p2:
                cv_profile = {"title": target, "role": target, "level": cv_level, "state": cv_state,
                              "skills": sorted(cv_skills_raw & set(MODEL_SKILLS))}
                show_range(predictor.predict_range(cv_profile), f"Estimated salary as {target} ({cv_level})")

            # --- Open positions -------------------------------------------------------------
            st.markdown("### Open positions for you")
            live, err = (live_jobs(adzuna.ROLE_QUERY[target], None if cv_state == "NO_STATE" else cv_state)
                         if use_live else (pd.DataFrame(), None))
            if err:
                st.warning(f"Live search not available: {err}. Showing saved postings only.")
            file_key = tuple((str(f), f.stat().st_mtime) for f in adzuna.saved_files(ROOT)
                             if f.parent.name == "adzuna")
            saved, saved_emb = load_saved_jobs(file_key)
            live_emb = embed_postings(live)

            pool = pd.concat([live.assign(score=live_emb @ cv_vec) if len(live) else live,
                              saved.assign(score=saved_emb @ cv_vec) if len(saved) else saved],
                             ignore_index=True)
            if pool.empty:
                st.info("No live or saved Adzuna postings yet (add the Adzuna keys to .env or run "
                        "scripts/adzuna_daily.py). Meanwhile, here are your best matches among the LinkedIn "
                        "postings the app was built on (2023–24: examples of fitting jobs, no longer open).")
                ex = top10.assign(
                    state=top10["state"].fillna("–"),
                    salary_txt=top10["salary"].map(lambda s: f"${s / 1000:.0f}k" if pd.notna(s) else "–"),
                    why=top10["text"].str.slice(0, 180) + "…",
                )
                st.dataframe(
                    ex[["title", "company_name", "role", "level", "state", "salary_txt", "score", "why"]]
                    .rename(columns={"title": "Title", "company_name": "Company", "role": "Role", "level": "Level",
                                     "state": "State", "salary_txt": "Salary", "score": "Match",
                                     "why": "Best-matching part of the posting"}),
                    hide_index=True, width="stretch",
                    column_config={"Match": st.column_config.ProgressColumn(
                        "Match", min_value=0.0, max_value=1.0, format="%.2f")},
                )
            else:
                pool = pool.drop_duplicates("adzuna_id", keep="first")      # live first: freshest info wins
                pool = pool[pool["level"].isin(levels)]
                if only_posted:
                    pool = pool[pool["salary_type"] == "posted"]
                if role_filter:
                    pool = pool[pool["role"].isin(role_filter)]
                n_show = st.slider("How many postings", 5, 25, 10, key="n_open")
                shown = (pool.sort_values("score", ascending=False)
                             .drop_duplicates("company").head(n_show))
                st.caption(f"{int((pool['found_by'] == 'live').sum())} found live now + "
                           f"{int((pool['found_by'] == 'saved').sum())} saved postings published in the last 30 days. "
                           "Ranked by meaning against your CV (Adzuna gives a 500-character snippet per posting). "
                           "Max one posting per company.")
                # Full descriptions (read from the links on request) make the skill check much better
                n_full = sum(bool(st.session_state.get(f"desc_{j}", "").strip()) for j in shown["adzuna_id"])
                if st.button(f"🔍 Read the full descriptions of these {len(shown)} postings to see the skills I'm missing",
                             key="fetch_all", disabled=n_full == len(shown)):
                    bar = st.progress(0.0, text="Reading the postings…")
                    failed = 0
                    for i, r in enumerate(shown.itertuples(), start=1):
                        if not st.session_state.get(f"desc_{r.adzuna_id}", "").strip():
                            text, _ = fetch_description(r.url)
                            if text:
                                st.session_state[f"desc_{r.adzuna_id}"] = text
                            else:
                                failed += 1
                        bar.progress(i / len(shown), text=f"Reading the postings… {i}/{len(shown)}")
                    bar.empty()
                    n_full = sum(bool(st.session_state.get(f"desc_{j}", "").strip()) for j in shown["adzuna_id"])
                    if failed:
                        st.caption(f"{failed} sites did not allow automatic reading: for those the snippet is used.")

                missing_count, have_count = {}, {}
                for r in shown.itertuples():
                    job_txt = st.session_state.get(f"desc_{r.adzuna_id}", "").strip()
                    from_full = bool(job_txt)
                    job_sk = set(extract_skills(f"{r.title} {job_txt or r.description}"))
                    have_sk, miss_sk = sorted(job_sk & cv_skills), sorted(job_sk - cv_skills)
                    for sk in miss_sk:
                        missing_count[sk] = missing_count.get(sk, 0) + 1
                    for sk in have_sk:
                        have_count[sk] = have_count.get(sk, 0) + 1
                    status = "🟢 Live now" if r.found_by == "live" else f"🕓 Saved on {r.collected_on}"
                    posted = f"posted {int(r.days_old)} days ago" if pd.notna(r.days_old) else ""
                    with st.container(border=True):
                        a, b = st.columns([3, 1])
                        a.markdown(f"**{r.title}** · {r.company}")
                        a.caption(" · ".join(x for x in [status, posted, str(r.location), r.role, r.level,
                                                          f"match {r.score:.2f}"] if x and x != "nan"))
                        if isinstance(r.url, str):
                            a.markdown(f"[Open the posting and apply ↗]({r.url})")
                        if r.salary_type in ("posted", "estimated"):
                            mid = (r.salary_min + r.salary_max) / 2
                            label = "Posted salary" if r.salary_type == "posted" else "Adzuna estimate"
                            b.metric(label, money(mid),
                                     help=f"{money(r.salary_min)} – {money(r.salary_max)}" if r.salary_min != r.salary_max else None)
                        else:
                            jr = predictor.predict_range({"title": r.title, "role": r.role, "level": r.level,
                                                          "state": r.state, "skills": sorted(
                                                              set(extract_skills(str(r.description))) & set(MODEL_SKILLS))})
                            b.metric("Model estimate", money(jr["p50"]),
                                     help=f"No salary in the posting. P10–P90: {money(jr['p10'])} – {money(jr['p90'])}")
                        if job_sk:
                            a.markdown(("✅ **You have:** " + ", ".join(have_sk) if have_sk else "✅ **You have:** –")
                                       + "  \n" + ("❌ **You're missing:** " + ", ".join(miss_sk) if miss_sk
                                                   else "🎉 **You have every skill it mentions**"))
                        a.caption("Skills read from the full description" if from_full else
                                  "Skills read from the 500-character snippet only (use 🔍 above for the full description)")
                        with a.expander("Description (full)" if from_full else "Description (snippet)"):
                            st.write(job_txt if from_full else str(r.description))

                        # --- Application for THIS posting (human in the loop: nothing is sent) ---
                        draft_key, cv_key = f"draft_{r.adzuna_id}", f"cv_{r.adzuna_id}"
                        slug = f"{str(r.company)[:30]}_{r.adzuna_id}".replace(" ", "_").replace("/", "-")
                        with a.expander("✍️ Prepare my application: adapted CV + cover letter",
                                        expanded=draft_key in st.session_state or cv_key in st.session_state):
                            msg_key = f"fetchmsg_{r.adzuna_id}"
                            st.button("🔗 Read the full description from the link", key=f"fetch_{r.adzuna_id}",
                                      on_click=fill_description, args=(r.adzuna_id, r.url))
                            if msg_key in st.session_state:
                                ok, msg = st.session_state[msg_key]
                                (st.success if ok else st.warning)(msg)
                            full = st.text_area(
                                "Full job description (read from the link, or paste it yourself)",
                                key=f"desc_{r.adzuna_id}", height=160,
                                placeholder="Empty = it will try to read the link when you click the blue button. "
                                            "If the site blocks it, open the posting and paste the description.")
                            notes = st.text_input("Anything to stress or avoid in the letter? (optional)",
                                                  key=f"notes_{r.adzuna_id}",
                                                  placeholder="e.g. mention my bootcamp project, I can relocate")
                            description = full.strip() or str(r.description)
                            make_both = st.button("✨ Adapt my CV and write my cover letter",
                                                  key=f"both_{r.adzuna_id}", type="primary", width="stretch")
                            c1, c2 = st.columns(2)
                            make_cv = c1.button("Only the CV", key=f"cvbtn_{r.adzuna_id}", width="stretch") or make_both
                            make_letter = c2.button("Only the letter", key=f"btn_{r.adzuna_id}",
                                                    width="stretch") or make_both
                            if (make_cv or make_letter) and not full.strip():
                                with st.spinner("Reading the full description from the link…"):
                                    fetched, why = fetch_description(r.url)
                                if fetched:
                                    description = fetched
                                    st.caption(f"Using the full description from {why}.")
                                else:
                                    st.caption(f"Could not read the link ({why}): using the Adzuna snippet. "
                                               "Paste the description for a better result.")
                            if make_cv:
                                with st.spinner("1/2 · Adapting your CV to this job and to ATS filters…"
                                                if make_both else "Adapting your CV to this job and to ATS filters…"):
                                    try:
                                        st.session_state[cv_key] = write_tailored_cv(
                                            load_llm(), cv_text, r.title, r.company, description)
                                        st.session_state[f"ats_{r.adzuna_id}"] = f"{r.title} {description}"
                                    except Exception as e:
                                        st.error(f"Could not write the CV: {e}. Check LLM_PROVIDER and the API "
                                                 "key in .env, or wait a minute (free-plan limit).")
                            if make_letter:
                                salary_txt = (f"{money(r.salary_min)} – {money(r.salary_max)}"
                                              if r.salary_type == "posted" else "not published")
                                with st.spinner("2/2 · Writing your cover letter…" if make_both
                                                else "Writing your cover letter…"):
                                    try:
                                        st.session_state[draft_key] = write_application(
                                            load_llm(), cv_text, r.title, r.company, r.location, salary_txt,
                                            description, notes)
                                    except Exception as e:
                                        st.error(f"Could not write the letter: {e}. Check LLM_PROVIDER and the "
                                                 "API key in .env, or wait a minute (free-plan limit).")

                            if cv_key in st.session_state:
                                cv_md, changes = split_cv_and_changes(st.session_state[cv_key])
                                st.markdown("#### 📄 Your CV for this job")
                                job_txt = st.session_state.get(f"ats_{r.adzuna_id}", f"{r.title} {description}")
                                before, _, _ = ats_check(job_txt, cv_text)
                                after, matched, missing = ats_check(job_txt, cv_md)
                                if after is not None:
                                    m1, m2 = st.columns(2)
                                    m1.metric("ATS keyword match", f"{after:.0%}",
                                              delta=f"{(after - before) * 100:+.0f} pts vs your original CV",
                                              help="Share of the posting's skills that appear in the CV, the way "
                                                   "an ATS scores it. Paste the full description for a real check.")
                                    m2.markdown("**Keywords covered:** " + (", ".join(matched) or "–"))
                                    if missing:
                                        m2.markdown("**Asked for, not in your CV:** " + ", ".join(missing))
                                        m2.caption("Add them only if they are true (e.g. a course or a project).")
                                else:
                                    st.caption("No skills found in the snippet: paste the full description "
                                               "to get the ATS keyword check.")
                                with st.container(border=True):
                                    st.markdown(cv_md)
                                if changes:
                                    st.info(changes)
                                d1, d2, d3 = st.columns(3)
                                file_downloads(d1, d2, d3, cv_md, f"CV_{slug}", r.adzuna_id, is_markdown=True)

                            if draft_key in st.session_state:
                                letter = st.session_state[draft_key]
                                st.markdown("#### ✉️ Your cover letter")
                                with st.container(border=True):
                                    st.text(letter)
                                l1, l2, l3 = st.columns(3)
                                file_downloads(l1, l2, l3, letter, f"Cover_letter_{slug}", r.adzuna_id,
                                               is_markdown=False)

                            if cv_key in st.session_state or draft_key in st.session_state:
                                st.caption("Nothing was sent. Read both once before you apply: "
                                           "the facts must match your real CV.")

                # --- Missing skills across the postings shown -------------------------------------
                st.markdown(f"### Skills you're missing in these {len(shown)} postings")
                if missing_count:
                    miss_df = (pd.DataFrame({"skill": list(missing_count), "postings": list(missing_count.values())})
                                 .sort_values("postings", ascending=False).head(15))
                    chart = (alt.Chart(miss_df)
                               .mark_bar(color="#c62828")
                               .encode(x=alt.X("postings:Q", title="postings that ask for it",
                                               axis=alt.Axis(tickMinStep=1, format="d")),
                                       y=alt.Y("skill:N", sort="-x", title=None,
                                               axis=alt.Axis(labelOverlap=False, labelLimit=260)),
                                       tooltip=["skill", "postings"])
                               .properties(height=alt.Step(26)))
                    st.altair_chart(chart, width="stretch")
                else:
                    st.success("These postings don't mention any skill that is missing in your CV. 🎉")
                st.caption(f"{n_full} of {len(shown)} postings checked with their full description, the rest with "
                           "the snippet. Click 🔍 above to read the full descriptions.")

            # --- Skill gap -------------------------------------------------------------------
            st.markdown("### Skills to learn (market view)")
            g1, g2 = st.columns(2, gap="large")
            with g1:
                gap_top = gap.head(12).reset_index().rename(columns={"index": "skill"})
                if gap_top.empty:
                    st.success("Your CV covers the skills of your 30 best matches. 🎉")
                else:
                    chart = (alt.Chart(gap_top, title="Asked for by the 30 jobs most similar to your CV, missing in your CV")
                               .mark_bar(color="#1565c0")
                               .encode(x=alt.X("share:Q", axis=alt.Axis(format="%"), title="share of postings"),
                                       y=alt.Y("skill:N", sort="-x", title=None, axis=alt.Axis(labelOverlap=False, labelLimit=260)),
                                       tooltip=["skill", "postings", alt.Tooltip("share:Q", format=".0%")])
                               .properties(height=alt.Step(26)))
                    st.altair_chart(chart, width="stretch")
            with g2:
                base, gains = what_if(profile_key(cv_profile))
                wanted = gains[gains["skill"].isin(gap.index[:15]) & (gains["gain_usd"] > 0)].head(6)
                if not wanted.empty:
                    st.markdown(f"**Salary effect of the most asked-for missing skills** (now {money(base)})")
                    for r in wanted.itertuples():
                        st.markdown(f"- **{r.skill}**: {r.gain_pct:+.1f}% ({r.gain_usd:+,.0f} $)")
                    st.caption("Model associations, not promises.")
                st.caption("Based on the full descriptions of the 30 most similar postings in our LinkedIn data "
                           "(Adzuna snippets are too short to read skills reliably).")
                st.caption("Skills are matched with a dictionary (like an ATS keyword filter): write the broad "
                           "skill next to the tool in your CV, e.g. 'machine learning (scikit-learn, XGBoost)'.")

# ============================================================================
# Tab 3 – Market
# ============================================================================
with tab_market:
    jobs_meta, *_ = load_index()
    raw_skills, _ = load_job_skills()

    st.subheader("What each role asks for")
    m_role = st.selectbox("Role", ROLES, key="market_role")
    in_role = jobs_meta[jobs_meta["role"] == m_role]
    counts = pd.Series([s for jid in in_role["job_id"] for s in raw_skills.get(jid, set())],
                       dtype=object).value_counts()
    share = (counts / len(in_role)).head(15).rename("share").reset_index().rename(columns={"index": "skill"})
    m1, m2 = st.columns(2, gap="large")
    with m1:
        chart = (alt.Chart(share, title=f"Top skills in {len(in_role)} {m_role} postings")
                   .mark_bar(color="#1565c0")
                   .encode(x=alt.X("share:Q", axis=alt.Axis(format="%"), title="share of postings"),
                           y=alt.Y("skill:N", sort="-x", title=None, axis=alt.Axis(labelOverlap=False, labelLimit=260)),
                           tooltip=["skill", alt.Tooltip("share:Q", format=".0%")])
                   .properties(height=alt.Step(26)))
        st.altair_chart(chart, width="stretch")
    with m2:
        sal = jobs_meta.dropna(subset=["salary"])
        sal = sal[sal["role"].isin(ROLES)]
        box = (alt.Chart(sal, title="Posted salaries per role (LinkedIn 2023–24)")
                 .mark_boxplot(extent=1.5, outliers=False)
                 .encode(x=alt.X("salary:Q", title="yearly salary ($)", axis=alt.Axis(format="~s")),
                         y=alt.Y("role:N", title=None, sort=ROLES),
                         color=alt.condition(alt.datum.role == m_role, alt.value("#1565c0"), alt.value("#b0bec5")))
                 .properties(height=280))
        st.altair_chart(box, width="stretch")
        summary = sal.groupby("role")["salary"].agg(postings="count", median="median").reindex(ROLES)
        st.dataframe(summary.style.format({"median": "${:,.0f}"}), width="stretch")

    clusters = load_clusters()
    if clusters is not None:
        st.subheader("Hidden job profiles (clusters of job descriptions)")
        prof = (clusters.merge(jobs_meta[["job_id", "salary"]], on="job_id", how="left")
                        .groupby("cluster_name")
                        .agg(postings=("job_id", "size"),
                             main_role=("role", lambda r: r.value_counts().index[0]),
                             salaries=("salary", "count"),
                             median_salary=("salary", "median"))
                        .sort_values("median_salary", ascending=False))
        st.dataframe(prof.style.format({"median_salary": "${:,.0f}"}), width="stretch")
        st.caption("From notebook 07: K-Means on the description embeddings, without using titles. "
                   "Medians based on few salaries are a hint, not a fact.")
