"""
Skillscope · Daily job-search AGENT for one CV
==============================================
Every time it runs (by hand, or once a morning with Windows Task Scheduler):

  1. (optional, --download) collects today's new postings with scripts/adzuna_daily.py
  2. gives the job-search agent (src/job_agent.py, notebook 08) a standing request in plain language,
     e.g. "data analyst or data scientist jobs in New York or remote, above 110k, no consulting firms"
  3. the AGENT decides what to search, which postings to read and which to recommend
     (LLM + tools: search_jobs, get_job_details, estimate_salary; hard limits in the code)
  4. the CODE checks the answer: only postings the tools really returned, not reported before
  5. writes the report  daily_matches/agent_<date>_<time>.md  and emails it (if EMAIL_* is in .env)
  6. if the LLM fails (rate limit, no key…), it falls back to the plain ranking of daily_matches.py,
     so you still get your matches

It only searches and reports. It never applies to any job: you open the app (📄 Your CV) to adapt
your CV and write the cover letter for the postings you like.

Usage (from the project folder):
  .venv\\Scripts\\python.exe scripts\\daily_agent.py --download
  .venv\\Scripts\\python.exe scripts\\daily_agent.py --request "ML engineer jobs in California above 150k"

The request can also live in a text file:  data/agent_request.txt  (one paragraph, your own words).
"""
import argparse
import json
import re
import subprocess
import sys
from datetime import date, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import daily_matches as dm                            # noqa: E402  (same CV reading, postings, email, history)
from src.chunking import chunk_text, load_tokenizer   # noqa: E402
from src.matching import LEVEL_WINDOW, embed_cv       # noqa: E402

REQUEST_FILE = ROOT / "data" / "agent_request.txt"
DEFAULT_REQUEST = ("Find new data analyst or analytics jobs that fit my CV, in my state or remote, "
                   "with a published salary above 100k. Recommend the 3 best and explain in one sentence "
                   "why each one fits me.")
# Rules added to every request. The skill comparison is done by the code (skill dictionary, full description),
# so the LLM must not make up "skills" such as "enterprise-AI strategy" or "Kaggle techniques".
RULES = ("\nOnly recommend postings you found with the tools, with their links. "
         "Do not write a list of missing skills and do not invent skills: the email adds a skill comparison "
         "made from the full job descriptions. If you mention a skill, use only names from the "
         "skills_missing lists returned by get_job_details. Do not copy or quote the job descriptions.")


SKILL_GAP = re.compile(r"(missing|brush(ing)? up|not (mentioned|listed|in your cv)|to learn|skill gap|"
                       r"upskill|worth (learning|developing)|competitiveness|sharpen)", re.I)
BRUSH_UP = re.compile(r"[,;]?\s*(and|&)?\s*(which|what|the)?\s*skills?\s+(i|you)\s+should\s+brush\s+up\b[^.]*",
                      re.I)


def remove_invented_skills(answer):
    """Drop the LLM's own 'skills you should learn' paragraphs (it makes up things like 'model-health
    monitoring') and any job description it pasted. The skill comparison in the email is made by the code
    from the full descriptions; the full posting is one click away (its link)."""
    out, dropping = [], False
    # no pasted job descriptions: "Description: …" lines, quoted text, or long paragraphs without a link
    kept = [l for l in answer.splitlines()
            if not re.match(r"\s*([-*•]\s*)?(\*\*|_)?\s*(job\s+)?(description|snippet|summary of the (role|posting))\b",
                            l, re.I)
            and not l.lstrip().startswith(">")]
    answer = "\n".join(kept)
    for block in re.split(r"\n\s*\n", answer.strip()):
        if len(block) > 400 and "http" not in block and not block.lstrip().startswith(("|", "-", "*", "1")):
            continue
        lines = [l for l in block.splitlines() if l.strip()]
        is_list = bool(lines) and all(re.match(r"\s*([-*•]|\d+\.)\s", l) for l in lines)
        if SKILL_GAP.search(block) and "skill" in block.lower() and not block.lstrip().startswith("|"):
            dropping = True                      # the heading/sentence of a skills paragraph
            continue
        if dropping and (is_list or SKILL_GAP.search(block)):
            continue                             # its bullet list, or the closing "brush up on…" sentence
        dropping = False
        out.append(block)
    return "\n\n".join(out)


def agent_report(answer, recommended, jobs, args, request, cv_skills=frozenset()):
    lines = [f"# Your job agent – {date.today():%d %b %Y}", "",
             f"**Your request:** _{request}_", "",
             f"CV: `{'your CV saved in the app' if Path(args.cv) == dm.PROFILE_CV else Path(args.cv).name}` · "
             f"level {args.level} · state {'any / remote' if args.state in (None, 'NO_STATE') else args.state}", "",
             "## What the agent found", "", answer.strip(), ""]
    if recommended:
        lines += ["## Your skills vs. these postings", ""]
        for jid in recommended:
            r = jobs[jid]
            have, miss, full = dm.skills_vs_cv(r.title, getattr(r, "description", ""), r.url, set(cv_skills))
            lines.append(f"- **{r.title} · {r.company}**: {dm.skills_line(have, miss, full)}")
        lines.append("")
        # The code checks the LLM's answer: every link must be a posting the search tools really returned,
        # and new for you. One short line for the reader; problems, if any, are listed below it.
        lines += [f"✅ All {len(recommended)} postings above are real and new for you." if len(recommended) > 1
                  else "✅ The posting above is real and new for you.", ""]
    mentioned = list(dict.fromkeys(re.findall(r"adzuna\.com/(?:details|land/ad)/(\d+)", answer)))
    repeated = [i for i in mentioned if i in jobs and i not in recommended]
    if repeated:
        names = ", ".join(f"{jobs[i].title} · {jobs[i].company}" for i in repeated)
        lines += [f"ℹ️ Already sent on an earlier day, so not counted again: {names}.", ""]
    invented = [i for i in mentioned if i not in jobs]
    if invented:
        lines += [f"⚠️ The agent mentioned {len(invented)} posting(s) that its tools never returned "
                  f"({', '.join(invented)}): ignore them, they were not verified.", ""]
    lines += ["---", "Nothing was sent to any employer. Open the app (📄 Your CV) to adapt your CV and "
              "write the cover letter for the postings you like."]
    return "\n".join(lines)


def save(text, prefix):
    dm.OUT_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%d_%H%M")
    path, i = dm.OUT_DIR / f"{prefix}_{stamp}.md", 2
    while path.exists():                                   # never overwrite
        path, i = dm.OUT_DIR / f"{prefix}_{stamp}_{i}.md", i + 1
    path.write_text(text, encoding="utf-8")
    return path


def main():
    p = argparse.ArgumentParser(description="Daily job-search agent for one CV")
    p.add_argument("--cv", default=None, help="default: the CV saved in the app, else the example CV")
    p.add_argument("--level", default=None, choices=list(LEVEL_WINDOW))
    p.add_argument("--state", default=None)
    p.add_argument("--request", default=None, help="what the agent should look for, in plain language")
    p.add_argument("--download", action="store_true", help="run scripts/adzuna_daily.py first")
    p.add_argument("--test", action="store_true",
                   help="test email with offers: ignores and does not change the history of sent postings")
    args = p.parse_args()

    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env", override=True)
    # Settings saved in the app (📄 Your CV → daily email). Command-line options win over them.
    profile = dm.load_profile()
    use_profile = bool(profile) and args.cv is None
    args.cv = args.cv or (str(dm.PROFILE_CV) if use_profile and dm.PROFILE_CV.exists() else str(dm.DEFAULT_CV))
    args.level = args.level or (profile.get("level") if use_profile else None) or "Mid-Senior"
    args.state = args.state or (profile.get("state") if use_profile else None) or "NY"
    roles = profile.get("roles", []) if use_profile else []
    mail_to = profile.get("email") if use_profile else None
    request = (args.request or (profile.get("request") if use_profile else "")
               or (REQUEST_FILE.read_text(encoding="utf-8").strip() if REQUEST_FILE.exists() else "")
               or DEFAULT_REQUEST)

    if args.download:
        print("Collecting new postings (adzuna_daily.py)…")
        subprocess.run([sys.executable, str(ROOT / "scripts" / "adzuna_daily.py")], check=False)
    if use_profile and not profile.get("enabled") and not args.test:
        print("The daily email is turned off in the app (📄 Your CV). New postings were collected; no email sent.")
        return

    # --- the same inputs the app and notebook 08 use -----------------------------------
    from sentence_transformers import SentenceTransformer
    from src.salary import SalaryPredictor
    model_emb, tok = SentenceTransformer(dm.EMBED_MODEL), load_tokenizer()
    embed = lambda texts: model_emb.encode(texts, normalize_embeddings=True, convert_to_numpy=True)  # noqa: E731
    cv_text = dm.read_cv(args.cv)
    cv_skills = set(dm.expand_skills(set(dm.extract_skills(cv_text))))
    cv_vec, _ = embed_cv(cv_text, embed, chunker=lambda t: chunk_text(t, tok))
    saved = dm.saved_postings()
    seen = set(json.loads(dm.SEEN_FILE.read_text())) if dm.SEEN_FILE.exists() and not args.test else set()
    if len(saved):
        saved = saved[~saved["adzuna_id"].astype(str).isin(seen)]          # only postings not reported before

    # --- 1st choice: the agent --------------------------------------------------------
    try:
        from src.job_agent import JobSearchAgent
        from src.llm_config import create_chat_model
        agent = JobSearchAgent(create_chat_model(max_tokens=3000), ROOT, cv_text, cv_vec, args.level,
                               args.state, embed, SalaryPredictor(ROOT / "models"),
                               on_step=print, saved=(saved, None), only_posted_salary=True)
        full_request = BRUSH_UP.sub("", request).strip() + RULES   # old saved requests asked for skills
        answer, _ = agent.run(full_request)
        answer = remove_invented_skills(answer)
        recommended = [j for j in agent.recommended if j not in seen]       # the code checks the LLM
        text = agent_report(answer, recommended, agent.jobs, args, request, cv_skills)
        path = save(text, "agent")
        new_ids = recommended
        subject = f"Skillscope agent: {len(recommended)} new job matches"
        print(f"\nAgent: {agent.api_calls} Adzuna calls, {len(agent.jobs)} postings seen, "
              f"{len(recommended)} recommended and verified.")
    # --- fallback: plain ranking (no LLM) -----------------------------------------------
    except Exception as e:                                                  # noqa: BLE001
        print(f"\nThe agent could not run ({type(e).__name__}: {str(e)[:150]}). Using the plain ranking instead.")
        pool = saved.copy()
        pool["score"] = dm.embed_postings(pool, model_emb) @ cv_vec if len(pool) else []
        pool = pool[pool["level"].isin(LEVEL_WINDOW[args.level]) & (pool["salary_type"] == "posted")]
        if args.state and args.state.upper() != "NO_STATE":
            pool = pool[pool["state"].isin([args.state.upper(), "NO_STATE"])]
        if roles and "role" in pool:
            pool = pool[pool["role"].isin(roles)]
        top = pool.sort_values("score", ascending=False).drop_duplicates("company").head(5).reset_index(drop=True)
        args.top, args.any_salary = 5, False
        text = dm.report(top, args, cv_skills, len(pool), len(pool))   # same email, ranked by match with your CV
        path = save(text, "matches")
        new_ids = top["adzuna_id"].astype(str).tolist()
        subject = f"Skillscope: {len(new_ids)} new job matches"

    print("\n" + text + "\n")
    print(f"Report saved to {path}")
    if args.test:
        subject = "[TEST] " + subject
    result = dm.send_email(subject, text, to=mail_to) if new_ids else "nothing new to email"
    print(result)
    if not result.startswith("email failed") and not args.test:          # if the email failed, send these postings again next time
        dm.SEEN_FILE.write_text(json.dumps(sorted(seen | set(new_ids))))


if __name__ == "__main__":
    main()
