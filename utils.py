"""
utils.py
────────
Utility functions for the Hybrid Recommendation System:
  - Evaluation metrics (Precision@K, Recall@K, NDCG@K, Coverage, Diversity)
  - Session / auth helpers
  - Logging setup
  - Explanation generation
  - Caching helpers

Author : Hybrid RecSys Project
Version: 1.0.0
"""

import hashlib
import logging
import time
from functools import wraps
from typing import Any

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# Evaluation Metrics
# ──────────────────────────────────────────────────────────────────────────────

def precision_at_k(recommended: list, relevant: list, k: int) -> float:
    """
    Fraction of top-K recommended items that are relevant.

    Parameters
    ----------
    recommended : ranked list of item IDs (descending score)
    relevant    : ground-truth list of item IDs the user liked
    k           : cut-off rank

    Returns
    -------
    float in [0, 1]
    """
    if not recommended or not relevant or k <= 0:
        return 0.0
    top_k = set(recommended[:k])
    return len(top_k & set(relevant)) / k


def recall_at_k(recommended: list, relevant: list, k: int) -> float:
    """
    Fraction of relevant items that appear in top-K recommendations.
    """
    if not recommended or not relevant or k <= 0:
        return 0.0
    top_k = set(recommended[:k])
    return len(top_k & set(relevant)) / len(relevant)


def ndcg_at_k(recommended: list, relevant: list, k: int) -> float:
    """
    Normalised Discounted Cumulative Gain @ K.
    Rewards placing relevant items higher in the list.
    """
    if not recommended or not relevant or k <= 0:
        return 0.0
    relevant_set = set(relevant)

    dcg  = sum(
        1 / np.log2(rank + 2)
        for rank, item in enumerate(recommended[:k])
        if item in relevant_set
    )
    idcg = sum(
        1 / np.log2(rank + 2)
        for rank in range(min(len(relevant_set), k))
    )
    return dcg / idcg if idcg > 0 else 0.0


def f1_at_k(recommended: list, relevant: list, k: int) -> float:
    p = precision_at_k(recommended, relevant, k)
    r = recall_at_k(recommended, relevant, k)
    return 2 * p * r / (p + r) if (p + r) > 0 else 0.0


def coverage(
    all_recommendations: list[list],
    catalog_size: int,
) -> float:
    """
    Catalogue coverage: fraction of all items recommended at least once.
    """
    recommended_set = set(item for recs in all_recommendations for item in recs)
    return len(recommended_set) / catalog_size if catalog_size > 0 else 0.0


def intra_list_diversity(
    recommended_ids: list,
    feature_matrix: np.ndarray,
    id_to_idx: dict,
) -> float:
    """
    Mean pairwise cosine distance within the recommendation list.
    Higher ⟹ more diverse.
    """
    from sklearn.metrics.pairwise import cosine_similarity

    indices = [id_to_idx[i] for i in recommended_ids if i in id_to_idx]
    if len(indices) < 2:
        return 0.0
    vecs  = feature_matrix[indices]
    sims  = cosine_similarity(vecs)
    n     = len(indices)
    total = (sims.sum() - n) / (n * (n - 1))   # exclude diagonal
    return round(1 - total, 4)


def evaluate_model(
    model,                        # any object with .recommend(user_id, n)
    test_df:    pd.DataFrame,
    k:          int = 10,
    n_users:    int = 200,
    rating_threshold: float = 3.5,
) -> dict:
    """
    Batch-evaluate a recommendation model on the test set.

    Returns
    -------
    dict with mean Precision, Recall, NDCG, F1 @ K
    """
    logger.info(f"Evaluating model on {n_users} users (K={k}) …")

    test_users = test_df["userId"].unique()
    sample_users = np.random.choice(
        test_users, size=min(n_users, len(test_users)), replace=False
    )

    precisions, recalls, ndcgs, f1s = [], [], [], []

    for uid in sample_users:
        relevant = (
            test_df[
                (test_df["userId"] == uid) &
                (test_df["rating"] >= rating_threshold)
            ]["movieId"].tolist()
        )
        if not relevant:
            continue

        try:
            recs = model.recommend(uid, n=k)
            recommended = [r["movieId"] for r in recs]
        except Exception:
            continue

        precisions.append(precision_at_k(recommended, relevant, k))
        recalls.append(recall_at_k(recommended, relevant, k))
        ndcgs.append(ndcg_at_k(recommended, relevant, k))
        f1s.append(f1_at_k(recommended, relevant, k))

    results = {
        f"precision@{k}": round(np.mean(precisions), 4) if precisions else 0.0,
        f"recall@{k}":    round(np.mean(recalls),    4) if recalls    else 0.0,
        f"ndcg@{k}":      round(np.mean(ndcgs),      4) if ndcgs      else 0.0,
        f"f1@{k}":        round(np.mean(f1s),         4) if f1s        else 0.0,
        "n_evaluated":    len(precisions),
    }
    logger.info(f"Evaluation results: {results}")
    return results


# ──────────────────────────────────────────────────────────────────────────────
# Explanation Generation
# ──────────────────────────────────────────────────────────────────────────────

def generate_explanation(
    recommended_movie: pd.Series,
    source:            str,          # "collaborative" | "content" | "hybrid"
    similar_to:        str = "",
    score:             float = 0.0,
    shared_genres:     list  = None,
) -> str:
    """
    Human-readable explanation for a recommendation.
    """
    shared_genres = shared_genres or []
    movie_title   = recommended_movie.get("title", "this movie")
    genres        = recommended_movie.get("genres", "").replace("|", ", ")
    director      = recommended_movie.get("director", "")
    year          = int(recommended_movie.get("year", 0)) if recommended_movie.get("year") else None

    parts = []

    if source == "collaborative":
        parts.append("Users with similar taste also enjoyed this.")
    elif source == "content":
        if similar_to:
            parts.append(f"Similar to **{similar_to}** you liked.")
        if shared_genres:
            parts.append(f"Shares genres: *{', '.join(shared_genres[:3])}*.")
    elif source == "hybrid":
        parts.append("Recommended by both collaborative and content-based signals.")

    if director and director != "Unknown":
        parts.append(f"Directed by {director}.")
    if year:
        parts.append(f"Released in {year}.")
    if score > 0:
        pct = round(score * 100, 1)
        parts.append(f"Match score: **{pct}%**.")

    return " ".join(parts) if parts else "Recommended based on your profile."


# ──────────────────────────────────────────────────────────────────────────────
# Session / Auth helpers  (lightweight, no DB required)
# ──────────────────────────────────────────────────────────────────────────────

def _hash(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


DEMO_USERS = {
    "alice":   {"password": _hash("alice123"),   "userId": 1,   "name": "Alice"},
    "bob":     {"password": _hash("bob456"),     "userId": 2,   "name": "Bob"},
    "charlie": {"password": _hash("charlie789"), "userId": 3,   "name": "Charlie"},
    "demo":    {"password": _hash("demo"),       "userId": 42,  "name": "Demo User"},
}


def authenticate(username: str, password: str) -> dict | None:
    """Return user dict if credentials match, else None."""
    user = DEMO_USERS.get(username.lower())
    if user and user["password"] == _hash(password):
        return {"username": username, "userId": user["userId"], "name": user["name"]}
    return None


def get_demo_users() -> list[str]:
    return list(DEMO_USERS.keys())


# ──────────────────────────────────────────────────────────────────────────────
# Timing decorator
# ──────────────────────────────────────────────────────────────────────────────

def timeit(func):
    """Decorator that logs the execution time of a function."""
    @wraps(func)
    def wrapper(*args, **kwargs):
        t0  = time.perf_counter()
        out = func(*args, **kwargs)
        elapsed = time.perf_counter() - t0
        logger.debug(f"{func.__name__} completed in {elapsed:.3f}s")
        return out
    return wrapper


# ──────────────────────────────────────────────────────────────────────────────
# Misc helpers
# ──────────────────────────────────────────────────────────────────────────────

def movies_to_display(
    movie_ids:  list[int],
    movies_df:  pd.DataFrame,
    scores:     list[float] = None,
    sources:    list[str]   = None,
    explanations: list[str] = None,
) -> list[dict]:
    """
    Convert a list of movie IDs + optional metadata into display-ready dicts.
    """
    scores       = scores       or [0.0] * len(movie_ids)
    sources      = sources      or ["hybrid"] * len(movie_ids)
    explanations = explanations or [""] * len(movie_ids)

    display_list = []
    for mid, score, source, expl in zip(movie_ids, scores, sources, explanations):
        row = movies_df[movies_df["movieId"] == mid]
        if row.empty:
            continue
        r = row.iloc[0]
        display_list.append({
            "movieId":     int(mid),
            "title":       r.get("title", f"Movie {mid}"),
            "year":        int(r.get("year", 0)) if pd.notna(r.get("year")) else "N/A",
            "genres":      r.get("genres", "").replace("|", " · "),
            "director":    r.get("director", "Unknown"),
            "avg_rating":  round(float(r.get("avg_rating", 0)), 1),
            "popularity":  round(float(r.get("popularity", 0)), 1),
            "runtime_min": int(r.get("runtime_min", 0)) if pd.notna(r.get("runtime_min")) else "N/A",
            "language":    r.get("language", "English"),
            "score":       round(float(score), 4),
            "source":      source,
            "explanation": expl,
        })
    return display_list


def star_rating(rating: float) -> str:
    """Convert numeric rating to star emoji string."""
    full  = int(rating)
    half  = 1 if (rating - full) >= 0.5 else 0
    empty = 5 - full - half
    return "★" * full + "½" * half + "☆" * empty


def format_runtime(minutes: int) -> str:
    """Format runtime in minutes to 'Xh Ym'."""
    if not minutes or minutes == "N/A":
        return "N/A"
    h, m = divmod(int(minutes), 60)
    return f"{h}h {m}m" if h else f"{m}m"
