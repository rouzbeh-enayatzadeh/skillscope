"""
Skillscope job search agent.

Same pattern as the bootcamp notebook "1_agents_from_scratch": a chat model (llm_config.py),
tools described with JSON schemas, and a hand-written loop that runs the tools the model asks
for until it writes a final answer.

Tools (all read-only: the agent searches and recommends, it never applies to jobs)
- search_jobs(query, state):   open postings on Adzuna (live API, falls back to saved postings),
                               ranked by similarity with the CV and filtered to the CV's level
- get_job_details(job_id):     snippet, skills the CV has / misses, salary
- estimate_salary(...):        Skillscope salary model (P10 / median / P90)

Application drafts (human in the loop): after a search, YOU pick a posting and call
agent.draft_application(job_id) -> cover letter, CV changes for that posting, answers to common
questions and a checklist. The agent never sends anything: you review, edit and apply yourself.

Hard rules live in the code, not in the prompt: max 8 model calls, max 4 API searches,
level filter, one posting per company.

Save this file as src/job_agent.py.
"""
import json
import re
import time
from collections.abc import Callable
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from src import adzuna
from src.matching import LEVEL_WINDOW
from src.roles import role_family
from src.skills import extract_skills

MAX_STEPS = 8          # model calls per request
MAX_SEARCHES = 4       # Adzuna API calls per request (daily quota)
MAX_SEARCH_TOOL = 4    # search_jobs calls per request (live or saved)
MAX_DETAILS = 4        # get_job_details calls per request
RESULTS_PER_SEARCH = 6   # fewer postings per search = fewer tokens per step (free-tier limits)
RATE_LIMIT_RETRIES = 3   # wait and retry when the provider says "rate limit"

SYSTEM_PROMPT = """You are Skillscope's job search assistant for data and AI jobs in the United States.
You help ONE candidate, described below, find open postings that fit their CV and their request.

Candidate
- Level: {level}
- State: {state}
- Skills found in the CV: {skills}
- CV text: {cv_head}

How to work
1. Start with search_jobs using the job title that best fits the request and the CV.
2. If fewer than 5 good postings come back, try related titles (e.g. "analytics engineer", "bi analyst")
   or another location ("remote"). Do not repeat a search you already did.
3. Use get_job_details for the most promising postings before recommending them.
4. Respect the candidate's constraints (salary, location, company type). If a posting has no salary,
   use estimate_salary and say it is an estimate.
5. {salary_rule}
6. Be efficient: at most 3 searches and 3 get_job_details calls in total, then write the final answer.
   Never ask for the details of the same job twice.

Final answer (markdown, in the language of the user's request)
- 3 to 5 postings, best first. For each: **title** at company, location, salary (say if posted,
  Adzuna estimate or Skillscope estimate), the link, and one sentence on why it fits the CV.
- Then one short line with the 2-3 skills that appear most among the recommended postings and are
  missing in the CV. Only name a skill as missing if it is NOT mentioned anywhere in the CV text above.
Only recommend postings returned by the tools. Never invent postings, salaries or links."""

APPLICATION_PROMPT = """Write the candidate's cover letter for ONE job posting, ready to send.
Write in English (US job). Output ONLY the letter: no advice, no notes, no explanations, no headings.

STRICT RULES
- Use only facts that are in the candidate's CV. Never invent experience, employers, numbers,
  degrees, tools or achievements. If the posting asks for something the CV does not show, do not
  claim it (you may say the candidate is keen to learn it, once at most).
- No placeholders or brackets. If the hiring manager's name is unknown, write "Dear Hiring Manager,".
- Name and contact details: copy them exactly from the CV. If the CV has no name or no contact
  details, leave those lines out. Never make up a name, email, phone number or link.
- Do not add details to the CV's facts: no audiences, impact, frequency, team names or results that
  the CV does not state (if the CV says "built KPI dashboards", do not write "dashboards used by
  senior stakeholders").
- Use the posting's own words for requirements the candidate really meets (helps ATS filters).
- 250-320 words, 3-4 paragraphs, specific to this company and role, no clichés,
  ends with a call to action.

Candidate CV:
{cv}

Job posting:
- Title: {title}
- Company: {company}
- Location: {location}
- Salary: {salary}
- Description: {description}

Extra notes from the candidate: {notes}

Format (plain text, nothing before or after):
<Candidate full name - only if it is in the CV>
<contact line - only if it is in the CV>

<today's date: {today}>

Dear Hiring Manager,

<letter>

Sincerely,
<Candidate full name - only if it is in the CV>"""

CHECK_PROMPT = """You check a cover letter against the candidate's CV.
List every claim in the letter about the candidate (name, contact details, experience, tools,
results, audiences, responsibilities) that the CV does not support. Ignore statements about the
company or the job, and opinions or motivation ("I am excited", "I am eager to learn").
Answer ONLY with a JSON list of short exact quotes from the letter,
e.g. ["dashboards used by senior stakeholders"]. If every claim is supported, answer [].

Candidate CV:
{cv}

Cover letter:
{letter}"""

CV_PROMPT = """Rewrite the candidate's CV so it fits ONE job posting and passes ATS filters
(Applicant Tracking Systems that score a CV by the keywords of the posting). Write in English (US job).

STRICT RULES
- Keep every fact true: same employers, job titles, dates, degrees, numbers and tools as in the CV.
- Never add an experience, tool, skill, number or achievement that is not in the CV.
- You MAY: reorder sections and bullets, rewrite the summary, rephrase bullets with the posting's
  vocabulary when the CV supports it, put the most relevant skills first, shorten what is irrelevant.
- If something is missing (e.g. a phone number), leave it out. Do not use placeholders in the CV itself.

ATS RULES
- Use the posting's exact words for things the candidate really has (if the posting says
  "data visualization" and the CV says "dashboards in Tableau", write "data visualization (Tableau)").
- These keywords are in BOTH the posting and the CV, so each must appear word for word in the new CV,
  in the Skills section and, when possible, inside an experience bullet: {keywords}
- Put the posting's job title ("{title}") in the summary, if the candidate's experience fits it.
- Standard section names only (Summary, Skills, Experience, Education, Projects, Certifications,
  Languages). No tables, columns, icons or emojis. Each bullet starts with an action verb.
- These keywords are in the posting but NOT in the CV: {missing}. Do not add them.

Candidate CV:
{cv}

Job posting:
- Title: {title}
- Company: {company}
- Description: {description}

Answer in markdown, nothing before the CV:
# <Full name as in the CV>
<contact line as in the CV>
## Summary
(3 lines aimed at this role)
## Skills
(grouped, most relevant to the posting first, only skills that are in the CV)
## Experience
(### Job title - Employer, dates; then bullets, most relevant first)
## Education
(and Projects / Certifications / Languages if the CV has them)

Then a line with three dashes (---) and:
## What I changed
(3-5 bullets explaining the changes, so the candidate can check them)"""

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_jobs",
            "description": ("Search open data / AI job postings on Adzuna (published in the last 30 days). "
                            "Returns up to 6 postings that fit the candidate's level, ranked by similarity "
                            "with the CV (match 0-1). Each call uses API quota: do not repeat a search."),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string",
                              "description": "Job title words, e.g. 'data analyst', 'analytics engineer'"},
                    "state": {"type": "string",
                              "description": "Two-letter US state code (e.g. 'NY'), or 'remote', or '' for all US"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_job_details",
            "description": ("Details of one posting returned by search_jobs: description snippet, skills the "
                            "CV already has, skills it misses, salary and link."),
            "parameters": {
                "type": "object",
                "properties": {"job_id": {"type": "string", "description": "id from search_jobs"}},
                "required": ["job_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "estimate_salary",
            "description": ("Yearly salary range in USD from the Skillscope model (trained on 37,000 US "
                            "postings) for a job title, level and state, using the candidate's skills."),
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "level": {"type": "string",
                              "enum": ["Intern", "Junior", "Mid-Senior", "Senior", "Lead/Principal", "Director+"]},
                    "state": {"type": "string", "description": "Two-letter US state code or 'NO_STATE'"},
                },
                "required": ["title"],
            },
        },
    },
]


def invoke_with_retry(model, messages, on_step=lambda text: None):
    """Call the model; on a rate-limit error wait (as long as the provider asks) and retry;
    on a malformed tool call just ask again."""
    for attempt in range(RATE_LIMIT_RETRIES + 1):
        try:
            return model.invoke(messages)
        except Exception as exc:              # provider-specific class (groq.RateLimitError, ...)
            text = str(exc)
            is_limit = "rate limit" in text.lower() or "429" in text or "RateLimit" in type(exc).__name__
            parse_failed = "output_parse_failed" in text or "failed to call a function" in text.lower()
            if parse_failed and attempt < RATE_LIMIT_RETRIES:
                on_step("↻ the model sent a malformed tool call, asking again…")
                continue
            if not is_limit or attempt == RATE_LIMIT_RETRIES:
                raise
            wait = re.search(r"try again in (?:(\d+)m)?([\d.]+)s", text)
            seconds = (int(wait.group(1) or 0) * 60 + float(wait.group(2))) if wait else 20.0
            seconds = min(seconds + 1, 90)
            on_step(f"⏳ rate limit of the free plan, waiting {seconds:.0f}s…")
            time.sleep(seconds)


def invoke_long(model, messages, on_step=lambda text: None, retry_tokens=6000):
    """Call the model for a long answer (cover letter, CV). A reasoning model can spend the whole
    max_tokens on thinking and stop before writing (finish_reason 'length', no visible text):
    then ask once more with a higher token limit for this call only."""
    message = invoke_with_retry(model, messages, on_step)
    reason = str(message.response_metadata.get("finish_reason")).lower()
    if reason == "length" and not message.text.strip():
        on_step(f"🔁 the model used all its tokens for reasoning, retrying with max_tokens={retry_tokens}…")
        message = invoke_with_retry(model.bind(max_tokens=retry_tokens), messages, on_step)
    return message


def final_text(message):
    """Final answer text. If the provider cut it (finish_reason 'length'), keep what was written."""
    from src.llm_config import response_text
    try:
        return response_text(message)
    except ValueError:
        if message.text.strip():
            return message.text + "\n\n_(answer cut short by the model's length limit)_"
        raise ValueError("The model ran out of tokens before answering. "
                         "Use create_chat_model(max_tokens=3000, reasoning_effort=\"low\").")


def write_application(model, cv_text, title, company, location, salary, description, notes="",
                      on_step=lambda text: None):
    """Ready-to-send cover letter for ONE posting (plain text, no advice).
    Used by JobSearchAgent.draft_application and by the app."""
    prompt = APPLICATION_PROMPT.format(
        today=date.today().strftime("%B %d, %Y"), cv=" ".join(str(cv_text).split()[:600]), title=title, company=company, location=location,
        salary=salary, description=str(description or "")[:6000], notes=notes or "none")
    letter = final_text(invoke_long(model, [{"role": "user", "content": prompt}], on_step))
    return remove_placeholders(letter)


def remove_placeholders(letter):
    """The code decides, not the prompt: drop lines that are only a placeholder such as "[Your Name]"
    or "[Candidate]" (the model still writes them when the CV has no name, although the prompt forbids it)."""
    lines = [ln for ln in letter.splitlines() if not re.fullmatch(r"\s*\[[^\]\n]{1,40}\]\s*", ln)]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def check_letter(model, cv_text, letter, on_step=lambda text: None):
    """Second model call (LLM-as-judge): claims in the letter that the CV does not support.
    Returns a list of quotes ([] = all supported), or None if the check itself failed."""
    prompt = CHECK_PROMPT.format(cv=" ".join(str(cv_text).split()[:600]), letter=letter)
    try:
        raw = final_text(invoke_long(model, [{"role": "user", "content": prompt}], on_step))
        found = re.search(r"\[.*\]", raw, flags=re.S)
        claims = json.loads(found.group(0)) if found else None
        return [str(c) for c in claims] if isinstance(claims, list) else None
    except Exception:                      # the check is a help, never a reason to lose the draft
        return None


def ats_check(job_text, cv_text):
    """ATS-style keyword check: which skills of the posting appear in the CV.
    Returns (score 0-1 or None, matched keywords, missing keywords)."""
    wanted = set(extract_skills(str(job_text or "")))
    have = set(extract_skills(str(cv_text or "")))
    if not wanted:
        return None, [], []
    matched, missing = sorted(wanted & have), sorted(wanted - have)
    return len(matched) / len(wanted), matched, missing


def write_tailored_cv(model, cv_text, title, company, description, on_step=lambda text: None):
    """Full CV rewritten for ONE posting and for ATS filters (markdown).
    Facts stay the same; only order and wording change."""
    _, matched, missing = ats_check(f"{title} {description}", cv_text)
    prompt = CV_PROMPT.format(
        cv=" ".join(str(cv_text).split()[:900]), title=title, company=company,
        description=str(description or "")[:5000],
        keywords=", ".join(matched) or "none found", missing=", ".join(missing) or "none")
    return final_text(invoke_long(model, [{"role": "user", "content": prompt}], on_step))


def split_cv_and_changes(markdown):
    """Separate the CV from the '## What I changed' notes (the notes must not go into the Word file)."""
    parts = markdown.split("## What I changed", 1)
    cv = parts[0].rstrip()
    if cv.endswith("---"):
        cv = cv[:-3].rstrip()
    changes = "## What I changed" + parts[1] if len(parts) == 2 else ""
    return cv, changes


def parse_tool_arguments(raw_arguments):
    """Parse a tool-call JSON object and reject other JSON values (same as the bootcamp notebook)."""
    arguments = json.loads(raw_arguments or "{}") if isinstance(raw_arguments, str) else (raw_arguments or {})
    if not isinstance(arguments, dict):
        raise TypeError("Tool arguments must be a JSON object.")
    return arguments


def money(x):
    return f"${x / 1000:,.0f}k"


class JobSearchAgent:
    """
    agent = JobSearchAgent(model, project_root, cv_text, cv_vec, level, state, embed, predictor)
    answer, messages = agent.run("Find me data analyst jobs in New York paying more than 110k")

    model:      chat model from llm_config.create_chat_model()
    cv_vec:     normalized CV vector (same embedding model as the postings)
    embed:      function list[str] -> normalized vectors
    predictor:  src.salary.SalaryPredictor
    on_step:    optional callback(str) to show progress (print, or a Streamlit status box)
    saved:      optional (DataFrame, vectors) of saved Adzuna postings, used when the live API fails
    """

    def __init__(self, model, project_root, cv_text, cv_vec, level, state, embed, predictor,
                 on_step: Callable[[str], None] | None = None, saved=None, only_posted_salary=True):
        self.model, self.root = model, project_root
        self.cv_vec, self.level, self.state = cv_vec, level, state
        self.embed, self.predictor = embed, predictor
        self.cv_text = cv_text
        self.cv_skills = set(extract_skills(cv_text))
        self.cv_head = " ".join(cv_text.split()[:350])   # whole CV for a normal 1-page CV
        self.on_step = on_step or (lambda text: None)
        self.saved = saved
        self.only_posted_salary = only_posted_salary   # keep only postings whose employer published the salary
        self.jobs = {}            # every posting the tools returned: id -> row (the agent's "found" list)
        self.searches = []        # (query, state) already searched
        self.detailed = set()     # job ids whose details were already sent to the model
        self.recommended = []     # job ids that appear in the final answer (by their links)
        self.api_calls = 0
        self.tool_functions = {"search_jobs": self.search_jobs,
                               "get_job_details": self.get_job_details,
                               "estimate_salary": self.estimate_salary}

    # ------------------------------------------------------------------ tools
    def search_jobs(self, query, state=""):
        query, state = str(query).strip().lower(), str(state or "").strip()
        key = (query, state.upper())
        if key in self.searches:
            return "You already ran this search. Try another title or location."
        if len(self.searches) >= MAX_SEARCH_TOOL:
            return "Search limit reached for this request. Write the final answer now with the postings you have."
        self.searches.append(key)

        found, note = pd.DataFrame(), ""
        if self.api_calls < MAX_SEARCHES:
            self.api_calls += 1
            api_state = state.upper() if state.upper() in adzuna.STATE_NAMES else None
            live, err = adzuna.live_search(self.root, query, api_state)
            if err is None and len(live):
                found = adzuna.prepare(live[live["title"].map(adzuna.is_data_title)])
            elif err:
                note = f"(live search unavailable: {err}; showing saved postings) "
        else:
            note = "(API search limit reached for this request; showing saved postings) "

        if found.empty and self.saved is not None and len(self.saved[0]):
            df, _ = self.saved
            words = [w for w in re.split(r"\W+", query) if len(w) > 2]
            mask = df["title"].str.lower().apply(lambda t: all(w in t for w in words))
            if state.upper() in adzuna.STATE_NAMES:
                mask &= df["state"] == state.upper()
            found = df[mask].copy()

        if found.empty:
            return note + "No open postings found for this search."

        found = found.copy()
        if state.lower() == "remote":           # Adzuna has no remote filter: keep postings that say remote
            text = (found["title"].fillna("") + " " + found["location"].fillna("") + " "
                    + found["description"].fillna("")).str.lower()
            found = found[text.str.contains("remote")]
            if found.empty:
                return note + "No remote postings found for this search."
        found["role"] = found["title"].map(role_family)
        found = found[found["level"].isin(LEVEL_WINDOW[self.level])]
        if self.only_posted_salary:
            found = found[found["salary_type"] == "posted"]
            if found.empty:
                return note + ("No postings with a published salary for this search. "
                               "Try a broader title or another location.")
        if found.empty:
            return note + "Postings found, but none at the candidate's level."
        vecs = self.embed((found["title"].fillna("") + ". " + found["description"].fillna("")).tolist())
        found["match"] = np.asarray(vecs) @ self.cv_vec
        found = (found.sort_values("match", ascending=False)
                      .drop_duplicates("company").head(RESULTS_PER_SEARCH))

        rows = []
        for r in found.itertuples():
            self.jobs[str(r.adzuna_id)] = r
            rows.append({"id": str(r.adzuna_id), "title": r.title, "company": r.company,
                         "location": r.location,
                         "days_ago": None if pd.isna(r.days_old) else int(r.days_old),
                         "salary": self._salary_text(r), "match": round(float(r.match), 2)})
        self.on_step(f"🔎 search_jobs('{query}', '{state or 'all US'}') → {len(rows)} postings")
        return note + json.dumps(rows, ensure_ascii=False, separators=(",", ":"))

    def get_job_details(self, job_id):
        r = self.jobs.get(str(job_id))
        if r is None:
            return "Unknown job_id. Use an id returned by search_jobs."
        if str(job_id) in self.detailed:
            return "You already have the details of this job above. Do not ask again."
        if len(self.detailed) >= MAX_DETAILS:
            return "Detail limit reached for this request. Write the final answer now with what you have."
        self.detailed.add(str(job_id))
        job_skills = set(extract_skills(str(r.description)))
        self.on_step(f"📄 get_job_details: {r.title} · {r.company}")
        return json.dumps({
            "title": r.title, "company": r.company, "location": r.location,
            "snippet": str(r.description)[:350],
            "skills_in_cv": sorted(job_skills & self.cv_skills),
            "skills_missing": sorted(job_skills - self.cv_skills),
            "salary": self._salary_text(r),
            "link": f"https://www.adzuna.com/details/{r.adzuna_id}",
        }, ensure_ascii=False)

    def estimate_salary(self, title, level=None, state=None):
        profile = {"title": title, "role": role_family(title), "level": level or self.level,
                   "state": state or self.state,
                   "skills": sorted(self.cv_skills & set(self.predictor.meta["skills"]))}
        r = self.predictor.predict_range(profile)
        self.on_step(f"💰 estimate_salary: {title} ({profile['level']}, {profile['state']})")
        return (f"Skillscope estimate: {money(r['p10'])} – {money(r['p90'])}, median {money(r['p50'])} "
                "(about 7 in 10 real salaries fall in this range)")

    def _salary_text(self, r):
        if isinstance(getattr(r, "posted_pay", None), str):
            return f"{r.posted_pay} (posted by employer)"
        if r.salary_type in ("posted", "estimated") and pd.notna(r.salary_min):
            lo, hi = r.salary_min, r.salary_max
            rng = money(lo) if lo == hi else f"{money(lo)} – {money(hi)}"
            return f"{rng} ({'posted by employer' if r.salary_type == 'posted' else 'Adzuna estimate'})"
        return "not published"

    # ------------------------------------------------------------------ loop
    def run(self, request):
        salary_rule = ("All postings returned by the tools have a salary published by the employer: quote it."
                       if self.only_posted_salary else
                       "Prefer postings with a published salary and a high match score.")
        system = SYSTEM_PROMPT.format(level=self.level, state=self.state, salary_rule=salary_rule,
                                      skills=", ".join(sorted(self.cv_skills)) or "none detected",
                                      cv_head=self.cv_head)
        messages = [{"role": "system", "content": system}, {"role": "user", "content": request}]
        model = self.model.bind_tools(TOOLS)

        for step in range(MAX_STEPS):
            self.on_step(f"🧠 thinking (step {step + 1})…")
            message = self._invoke(model, messages)

            # No tool calls means the model has produced its final answer.
            if not message.tool_calls:
                if not message.text.strip():
                    raise RuntimeError("The provider returned no final answer.")
                answer = self._final_text(message)
                messages.append({"role": "assistant", "content": answer})
                self._remember_recommended(answer)
                return answer, messages

            # Keep the assistant turn that requested the tools, then run each one.
            messages.append(message)
            for call in message.tool_calls:
                try:
                    arguments = parse_tool_arguments(call["args"])
                    function = self.tool_functions.get(call["name"])
                    if function is None:
                        raise ValueError(f"Unknown tool: {call['name']}")
                    result = function(**arguments)
                except (TypeError, ValueError, KeyError) as exc:
                    result = f"Tool error: {exc}"
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": str(result)})

        # Out of steps: ask for a final answer with what was found, without tools
        messages.append({"role": "user", "content": "Stop searching now and give the final answer "
                                                    "with the postings you already found."})
        answer = self._final_text(self._invoke(self.model, messages))
        messages.append({"role": "assistant", "content": answer})
        self._remember_recommended(answer)
        return answer, messages

    def _remember_recommended(self, answer):
        """Job ids of the postings recommended in the final answer, in order (from their Adzuna links)."""
        ids = re.findall(r"adzuna\.com/(?:details|land/ad)/(\d+)", answer)
        self.recommended = [i for i in dict.fromkeys(ids) if i in self.jobs]

    def draft_recommended(self, n=3, save_dir=None, notes="", pause=20):
        """Draft an application for each of the first n recommended postings.

        One model call per posting; pause (seconds) between drafts keeps the free plan's
        tokens-per-minute limit happy. Returns a list of (job_id, markdown, saved path).
        """
        if not self.recommended:
            raise ValueError("No recommended postings yet: run agent.run(...) first.")
        drafts = []
        for k, job_id in enumerate(self.recommended[:n]):
            if k:
                self.on_step(f"⏸ waiting {pause}s before the next draft (free-plan limit)…")
                time.sleep(pause)
            text, path = self.draft_application(job_id, notes=notes, save_dir=save_dir)
            drafts.append((job_id, text, path))
        return drafts

    @staticmethod
    def _final_text(message):
        return final_text(message)

    def draft_application(self, job_id, job_description=None, notes="", save_dir=None):
        """Draft an application for ONE posting you chose (human in the loop: nothing is sent).

        job_description: optional full text of the posting (Adzuna only gives a 500-character snippet;
                         paste the full description from the link for a much better letter).
        notes:           anything to stress or avoid, e.g. "I can relocate", "mention my bootcamp project".
        save_dir:        folder to save the draft as markdown (e.g. ROOT / "applications").
        Returns (markdown text, saved path or None).
        """
        r = self.jobs.get(str(job_id))
        if r is None:
            raise ValueError("Unknown job_id: use an id from the agent's search results (agent.jobs).")
        self.on_step(f"✍️ drafting application: {r.title} · {r.company}")
        text = write_application(self.model, self.cv_text, r.title, r.company, r.location,
                                 self._salary_text(r), job_description or str(r.description), notes,
                                 on_step=self.on_step)
        self.on_step("🔍 checking the letter against the CV…")
        issues = check_letter(self.model, self.cv_text, text, self.on_step)
        if issues:
            text += ("\n\n---\n**⚠️ Check before sending – not supported by your CV:**\n"
                     + "\n".join(f"- {c}" for c in issues))
        elif issues is None:
            text += "\n\n---\n_(automatic check against the CV was not available: check the facts by hand)_"
        link = f"https://www.adzuna.com/details/{r.adzuna_id}"
        text = f"# {r.title} · {r.company}\n\n{r.location} · {self._salary_text(r)} · [posting]({link})\n\n{text}"

        path = None
        if save_dir is not None:
            folder = Path(save_dir)
            folder.mkdir(parents=True, exist_ok=True)
            slug = re.sub(r"[^a-z0-9]+", "_", f"{r.company}_{r.title}".lower()).strip("_")[:60]
            path = folder / f"{date.today().isoformat()}_{slug}.md"
            i = 2
            while path.exists():                         # never overwrite an earlier draft
                path = folder / f"{date.today().isoformat()}_{slug}_{i}.md"
                i += 1
            path.write_text(text, encoding="utf-8")
        return text, path

    def shortlist(self):
        """All postings the agent has seen in this request, as a table to pick from."""
        rows = [{"job_id": jid, "title": r.title, "company": r.company, "location": r.location,
                 "salary": self._salary_text(r), "match": round(float(r.match), 2)}
                for jid, r in self.jobs.items()]
        return pd.DataFrame(rows).sort_values("match", ascending=False).reset_index(drop=True) if rows else pd.DataFrame()

    def _invoke(self, model, messages):
        return invoke_with_retry(model, messages, self.on_step)


def describe(message):
    """One line per message, like the bootcamp notebook: role | content or requested tools."""
    if isinstance(message, dict):
        role, content = str(message["role"]), str(message.get("content") or "")
        tool_calls = message.get("tool_calls") or []
    else:
        role, content = message.type, message.text
        tool_calls = getattr(message, "tool_calls", [])
    if tool_calls:
        content = "requests tools: " + ", ".join(f"{c['name']}({c['args']})" for c in tool_calls)
    return f"{role:9} | {content[:110]}"
