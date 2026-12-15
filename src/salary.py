"""
Salary model helpers (Skillscope).

- Title encoding: TF-IDF + SVD fitted on the training titles only (no leakage).
- build_X(): turns the feature table into the model matrix.
- SalaryPredictor: loads the saved models and returns a P10 / P50 / P90 salary
  range plus SHAP explanations for one posting or one CV profile.

Save this file as src/salary.py.
"""
import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

CAT = ["role", "level", "state", "formatted_work_type", "industry"]
NUM = ["remote", "log_company_size", "is_data_job"]
N_TITLE_DIMS = 30


# --------------------------------------------------------------------------
# Title text -> numeric features
# --------------------------------------------------------------------------
def fit_title_encoder(titles, n_components=N_TITLE_DIMS, seed=42):
    """TF-IDF on words and word pairs, compressed with SVD. Fit on TRAIN titles only."""
    tfidf = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=3, sublinear_tf=True)
    X = tfidf.fit_transform(pd.Series(titles).fillna(""))
    svd = TruncatedSVD(n_components=min(n_components, X.shape[1] - 1), random_state=seed)
    svd.fit(X)
    return {"tfidf": tfidf, "svd": svd}


def title_features(encoder, titles, index=None):
    X = encoder["tfidf"].transform(pd.Series(titles).fillna(""))
    Z = encoder["svd"].transform(X)
    cols = [f"title_svd_{i}" for i in range(Z.shape[1])]
    return pd.DataFrame(Z, columns=cols, index=index)


def build_X(data, encoder, skill_cols, cat=CAT, num=NUM):
    """Model matrix: categoricals as strings, numerics, title SVD dims, skill flags."""
    X = data[cat + num + skill_cols].copy()
    for c in cat:
        X[c] = X[c].fillna("Unknown").astype(str)
    X = pd.concat([X, title_features(encoder, data["title"], index=data.index)], axis=1)
    return X


def skill_col(skill):
    return "skill_" + re.sub(r"\W", "_", skill)


# --------------------------------------------------------------------------
# Predictor for the app / CV matching
# --------------------------------------------------------------------------
class SalaryPredictor:
    """
    Usage:
        pred = SalaryPredictor("../models")
        pred.predict_range({"title": "Data Scientist", "role": "Data Scientist",
                            "level": "Mid-Senior", "state": "CA", "skills": ["python", "sql"]})
    """

    def __init__(self, model_dir):
        model_dir = Path(model_dir)
        self.meta = json.loads((model_dir / "salary_meta.json").read_text())
        self.encoder = joblib.load(model_dir / "title_encoder.joblib")
        self.p50 = CatBoostRegressor().load_model(str(model_dir / "salary_p50.cbm"))
        self.quant = CatBoostRegressor().load_model(str(model_dir / "salary_quantiles.cbm"))

    def _frame(self, profile):
        skills = {s.lower() for s in profile.get("skills", [])}
        row = {
            "title": profile.get("title", ""),
            "role": profile.get("role", "Other"),
            "level": profile.get("level", "Mid-Senior"),
            "state": profile.get("state", "NO_STATE"),
            "formatted_work_type": profile.get("work_type", "Full-time"),
            "industry": profile.get("industry", "Unknown"),
            "remote": int(profile.get("remote", 0)),
            "log_company_size": np.log1p(profile["company_size"]) if profile.get("company_size") else np.nan,
            "is_data_job": int(profile.get("is_data_job", 1)),
            # only used when the model was trained with several sources (LinkedIn + Adzuna)
            "source": profile.get("source", "linkedin"),
        }
        for skill, col in zip(self.meta["skills"], self.meta["skill_cols"]):
            row[col] = int(skill.lower() in skills)
        data = pd.DataFrame([row])
        return build_X(data, self.encoder, self.meta["skill_cols"], cat=self.meta["cat_features"])[self.meta["columns"]]

    def predict_range(self, profile):
        """Return the yearly salary range in dollars: P10, P50 (median) and P90.
        P10 / P90 are widened by the conformal correction saved in salary_meta.json
        (notebook 05, Step 5b): a separate correction for data jobs and for other jobs."""
        X = self._frame(profile)
        q = np.sort(self.quant.predict(X)[0])        # guard against crossing quantiles
        conf = self.meta.get("conformal", {})        # older model folders: no correction
        is_dj = int(profile.get("is_data_job", 1)) == 1
        shift = conf.get("q_data_jobs" if is_dj else "q_other", 0.0)
        return {"p10": float(np.exp(q[0] - shift)), "p50": float(np.exp(q[1])), "p90": float(np.exp(q[2] + shift))}

    def explain(self, profile, top=8):
        """Top features pushing this salary up or down, as % effect on the median prediction."""
        X = self._frame(profile)
        pool = Pool(X, cat_features=self.meta["cat_features"])
        shap = self.p50.get_feature_importance(pool, type="ShapValues")[0, :-1]
        contrib = group_title_dims(pd.Series(shap, index=X.columns))
        effect = (np.exp(contrib) - 1) * 100
        return effect.reindex(effect.abs().sort_values(ascending=False).index).head(top).round(1)


def group_title_dims(contrib):
    """Sum the SHAP values of all title SVD dims into one 'title (text)' feature."""
    title_mask = contrib.index.str.startswith("title_svd_")
    grouped = contrib[~title_mask].copy()
    grouped["title (text)"] = contrib[title_mask].sum()
    return grouped
