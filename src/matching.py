"""
CV -> job matching helpers (Skillscope).

Same logic as notebook 04, packed into functions so the Streamlit app can use it:

1. embed_cv():       CV text -> chunks (<= 256 tokens) -> one normalized vector (mean of chunk vectors)
2. rank_postings():  score every chunk of every posting against the CV, keep the BEST chunk per posting
3. diversify():      top n postings with a level filter, max one per company, no near-duplicates
4. skill_gap():      skills the matched postings ask for that the CV does not mention

Save this file as src/matching.py.
"""
import numpy as np
import pandas as pd

# Which posting levels to show for each CV level (embeddings see the topic of a job, not its seniority)
LEVEL_WINDOW = {
    "Intern": {"Intern", "Junior", "Unknown"},
    "Junior": {"Intern", "Junior", "Mid-Senior", "Unknown"},
    "Mid-Senior": {"Junior", "Mid-Senior", "Senior", "Unknown"},
    "Senior": {"Mid-Senior", "Senior", "Lead/Principal", "Unknown"},
    "Lead/Principal": {"Senior", "Lead/Principal", "Director+", "Unknown"},
    "Director+": {"Lead/Principal", "Director+", "Unknown"},
}


def embed_cv(text, encode, chunker=None):
    """CV text -> one unit vector. encode(list_of_texts) must return normalized vectors."""
    chunks = chunker(text) if chunker else [text]
    chunks = [c for c in chunks if c.strip()] or [text]
    vec = np.asarray(encode(chunks)).mean(axis=0)
    return vec / np.linalg.norm(vec), len(chunks)


def rank_postings(cv_vec, chunks, chunk_emb, jobs_meta):
    """Score each posting by its best-matching chunk (max pooling)."""
    scored = chunks[["job_id", "chunk_idx", "text"]].assign(score=chunk_emb @ cv_vec)
    best = scored.sort_values("score", ascending=False).drop_duplicates("job_id")
    return best.merge(jobs_meta, on="job_id", how="inner").reset_index(drop=True)


def diversify(ranked, job_emb, job_pos, n=10, levels=None, roles=None, max_sim=0.95):
    """Top n postings: optional level / role filter, max one per company, no near-duplicates."""
    selected, vecs, companies = [], [], set()
    for row in ranked.itertuples():
        if levels is not None and row.level not in levels:
            continue
        if roles and row.role not in roles:
            continue
        company = str(row.company_name)
        if company in companies:
            continue
        v = job_emb[job_pos[row.job_id]]
        if any(float(v @ w) > max_sim for w in vecs):
            continue
        selected.append(row.Index)
        vecs.append(v)
        companies.add(company)
        if len(selected) == n:
            break
    return ranked.loc[selected].reset_index(drop=True)


def skill_gap(top, cv_skills, job_skills):
    """Skills of the matched postings missing from the CV, ranked by how many postings ask for them.

    top: matched postings (needs job_id); job_skills: dict job_id -> set of skills.
    Returns (gap table, per-posting coverage list).
    """
    missing, coverage = [], []
    for jid in top["job_id"]:
        s = job_skills.get(jid, set())
        missing += sorted(s - cv_skills)
        coverage.append(len(s & cv_skills) / len(s) if s else np.nan)
    gap = pd.Series(missing, dtype=object).value_counts().rename("postings").to_frame()
    gap["share"] = gap["postings"] / max(len(top), 1)
    return gap, coverage


def rank_texts(cv_vec, emb):
    """Cosine similarity of the CV with a matrix of normalized vectors (e.g. Adzuna postings)."""
    return emb @ cv_vec
