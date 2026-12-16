"""
Skillscope · Find candidate skills the dictionary does not know yet (READ-ONLY)
==============================================================================
Idea: tools and technologies are written as proper names ("Snowflake", "dbt", "Looker", "PyTorch"),
so we look for words that are written the same way almost every time they appear, and that show up
in many postings. Everything the dictionary already recognises (src/skills.py, aliases included)
is removed, plus common words of job ads (states, months, "Benefits", "Equal Opportunity"…).

This module only SUGGESTS. It never changes the dictionary, so it cannot break the salary model
(which was trained with the skills of src/skills.py). A person decides what to add, by hand.

    from src.skill_discovery import find_new_terms
    table = find_new_terms(df["description"], df["company"])   # term, companies, postings, example
"""
import re
from collections import Counter, defaultdict

import pandas as pd

from src.skills import extract_skills

# A "tech-looking" token: starts with a letter, may contain letters, digits, + # . - (e.g. "dbt", "C++",
# "Node.js", "GPT-4", "scikit-learn"). Two capitalised words together are kept too ("Google Analytics").
TOKEN = re.compile(r"(?<![\w@/])[A-Za-z][A-Za-z0-9+#]*(?:[.\-][A-Za-z0-9+#]+)*(?![\w@])")

# Capitalised words that are frequent in job ads but are not skills.
NOT_SKILLS = set("""
a an and or the of to in on for with by at from as is are be we you our your their this that these those it its
i he she they them us all any each every some other more most such no not only own same so than too very can
will just should now also may must new one two three first well within across about into over under who what
when where which while how why if then there here both either per via etc using use used including include
inc llc ltd corp co company corporation group team teams department role roles position job jobs work working
experience experiences years year skills skill ability abilities knowledge strong excellent proven demonstrated
preferred required requirements requirement qualifications qualification responsibilities responsibility duties
summary overview description about benefits benefit salary pay compensation bonus equity insurance dental vision
medical health 401k pto paid time off holidays remote hybrid onsite on-site office full part-time full-time
contract temporary permanent opportunity opportunities employer equal employment eeo affirmative action veteran
veterans disability disabilities gender race religion color sex age national origin sexual orientation identity
status protected applicants applicant candidate candidates apply application please click today join
data analyst analysts analytics analysis scientist science engineer engineers engineering manager management
senior junior lead principal staff associate director head vp chief officer specialist consultant intern
business marketing sales finance financial operations product products customer customers client clients
service services solutions solution technology technologies technical platform platforms tools tool systems
system software development developer support research quality project projects program programs strategy
bachelor bachelors bachelor's master masters master's degree phd mba ba bs ms gpa
monday tuesday wednesday thursday friday saturday sunday january february march april may june july august
september october november december
usa us u.s america american united states state states city county north south east west new york california
texas florida illinois washington boston chicago san francisco los angeles seattle atlanta austin denver dallas
houston jersey virginia carolina georgia pennsylvania ohio michigan massachusetts colorado arizona minnesota
maryland oregon tennessee indiana missouri wisconsin utah nevada kentucky louisiana alabama iowa kansas
manhattan brooklyn dc
al ak az ar ca co ct de fl ga hi id il ia ks ky la me md ma mi mn ms mo mt ne nv nh nj nm ny nc nd oh ok or pa ri sc sd tn tx ut vt va wa wv wi wy
fortune date standard secret clearance type total series identification enforcement
dmv raleigh plano mclean charlotte president polygraph
chain country canada campus conduct exempt inclusion implements maintenance ranking
contract-to-hire c2c w2 1099 corp-to-corp ops nyc sf la hr it
key core great high highly level levels based global international world local national large small best
""".split())

ROMAN = re.compile(r"[ivx]+")
DOMAIN = re.compile(r"\.(com|org|net|io|gov|edu)$")
MIN_COMPANIES = 5           # a term must be used by at least this many different companies
ADJECTIVE = re.compile(r"-(powered|driven|enabled|native|based|first|focused|oriented|related|level|facing)$")
CASE_CONSISTENCY = 0.8      # ...and be written with the same capitalisation ≥ 80 % of the time


def _known(term):
    """True if the dictionary (with its regex and aliases) already recognises the term ("LLMs" → "LLM").

    Some skills need other tools nearby to count (context rules, e.g. "R"), so the term is tested inside
    a short sentence with an anchor tool. We compare the sentence WITH and WITHOUT the term: if the
    dictionary finds something more, the term is known. Two anchors, so "Python" and "SQL" also work.
    """
    if len(term) > 3 and term.endswith("s") and term[-2].isupper() and _known(term[:-1]):
        return True
    for anchor in ("Python", "SQL"):
        base = extract_skills(f"Experience with {anchor}.")
        for t in (term, term.lower()):
            if extract_skills(f"Experience with {t} and {anchor}.") - base:
                return True
    return False


def find_new_terms(descriptions, companies=None, top=25, min_companies=MIN_COMPANIES, exclude=()):
    """Candidate skills: proper-name-like terms used by many companies that the dictionary does not detect.

    descriptions: posting texts. companies: the company of each posting (same order). We count COMPANIES,
    not postings, so one employer that repeats the same paragraph in 200 ads does not win.
    exclude: extra words to ignore (e.g. company names).
    Returns a DataFrame with columns term, companies, postings, example (most companies first).
    """
    exclude = {w.lower() for w in exclude} | NOT_SKILLS
    doc_freq = Counter()                 # in how many postings each term appears
    firms = defaultdict(set)             # which companies use each term
    spellings = defaultdict(Counter)     # how each term is written (to keep the usual spelling)
    example = {}
    companies = list(companies) if companies is not None else None
    for i, text in enumerate(descriptions):
        if not isinstance(text, str) or not text.strip():
            continue
        firm = companies[i] if companies is not None else i
        seen = set()
        for m in TOKEN.finditer(text):
            word = m.group(0).rstrip(".-")
            low = word.lower()
            if m.end() >= len(text) - 1:                 # last word may be cut (Adzuna gives 500 characters)
                continue
            if len(low) < 3 or ADJECTIVE.search(low) or low in exclude or low.isdigit() or ROMAN.fullmatch(low) or DOMAIN.search(low):
                continue
            after = text[m.end():m.end() + 2].lstrip(" ")
            if after.startswith(":"):                    # "Location:", "Date Posted:" = form labels
                continue
            before = text[max(0, m.start() - 3):m.start()].rstrip(" ")
            if word[0].isupper() and (not before or before[-1] in ".!?:;•*-–—)\n"):
                continue                                 # capital only because a sentence starts here
            spellings[low][word] += 1
            firms[low].add(firm)
            if low not in seen:
                seen.add(low)
                doc_freq[low] += 1
                if low not in example:
                    s, e = max(0, m.start() - 60), min(len(text), m.end() + 60)
                    example[low] = "…" + " ".join(text[s:e].split()) + "…"

    rows = []
    for low in sorted(firms, key=lambda w: (-len(firms[w]), -doc_freq[w])):
        if len(firms[low]) < min_companies or len(rows) >= top:
            break
        forms = spellings[low]
        usual, usual_n = forms.most_common(1)[0]
        # plain Title-case words ("Maintenance", "Inclusion") are often headings, so they must be written
        # that way almost always; ETL, MLOps, PySpark, GPT-4 look like tools already
        plain_title = usual[:1].isupper() and usual[1:].islower() and usual.isalpha()
        consistent = usual_n / sum(forms.values()) >= (0.97 if plain_title else CASE_CONSISTENCY)
        # tool-like spelling: a capital letter in the middle of a sentence (Snowflake, PyTorch), a digit (GPT-4)
        # or + # (C++). Ordinary lowercase words ("hands-on", "real-time") are left out. Limitation: brands
        # written all in lowercase, like "dbt", are missed.
        looks_like_name = usual != usual.lower() or any(c in usual for c in "+#") or any(c.isdigit() for c in usual)
        if not (consistent and looks_like_name) or _known(usual):
            continue
        rows.append({"term": usual, "companies": len(firms[low]), "postings": doc_freq[low], "example": example[low]})
    return pd.DataFrame(rows, columns=["term", "companies", "postings", "example"])
