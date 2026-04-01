"""
model.py
────────
Core recommendation algorithms for the Hybrid Recommendation System.

Implements:
  1. CollaborativeFilter  – User-User and Item-Item CF via cosine similarity
  2. ContentBasedFilter   – TF-IDF + numeric feature cosine similarity
  3. HybridRecommender    – Weighted combination + cold-start fallback
  4. ModelPersistence     – Save / load via joblib

Author : Hybrid RecSys Project
Version: 1.0.0
"""

import logging
import os
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

logger = logging.getLogger(__name__)

MODELS_DIR = Path(__file__).parent / "models"
MODELS_DIR.mkdir(exist_ok=True)


# ──────────────────────────────────────────────────────────────────────────────
# 1. Collaborative Filtering
# ──────────────────────────────────────────────────────────────────────────────

class CollaborativeFilter:
    """
    Memory-based Collaborative Filtering.

    Supports both:
      • mode="user"  – User-User CF (find similar users, use their ratings)
      • mode="item"  – Item-Item CF (find similar items to those the user liked)

    Ratings matrix uses NaN for unrated items; similarity is computed on the
    mean-centred matrix to correct for user rating bias.
    """

    def __init__(self, mode: str = "item", n_neighbors: int = 30):
        assert mode in ("user", "item"), "mode must be 'user' or 'item'"
        self.mode        = mode
        self.n_neighbors = n_neighbors
        self.ui_matrix:  Optional[pd.DataFrame] = None   # users × movies (raw)
        self.norm_matrix: Optional[np.ndarray]  = None   # mean-centred filled
        self.sim_matrix:  Optional[np.ndarray]  = None
        self._user_ids:   Optional[np.ndarray]  = None
        self._movie_ids:  Optional[np.ndarray]  = None
        self._fitted      = False

    # ── Fit ──────────────────────────────────────────────────────────────────
    def fit(self, ui_matrix: pd.DataFrame) -> "CollaborativeFilter":
        logger.info(f"Fitting {self.mode}-{self.mode} CF …")
        self.ui_matrix  = ui_matrix
        self._user_ids  = ui_matrix.index.to_numpy()
        self._movie_ids = ui_matrix.columns.to_numpy()

        # Mean-centre per user (subtract each user's mean rating)
        raw  = ui_matrix.values.astype(float)
        means = np.nanmean(raw, axis=1, keepdims=True)
        centred = raw - means
        centred = np.nan_to_num(centred, nan=0.0)  # fill NaN with 0 after centering

        if self.mode == "user":
            self.norm_matrix = centred                  # (users, movies)
            self.sim_matrix  = cosine_similarity(centred)
        else:  # item
            self.norm_matrix = centred.T                # (movies, users)
            self.sim_matrix  = cosine_similarity(centred.T)

        logger.info(
            f"CF similarity matrix: {self.sim_matrix.shape}  "
            f"({self.mode}-based)"
        )
        self._fitted = True
        return self

    # ── Predict single rating ─────────────────────────────────────────────────
    def predict_rating(self, user_id: int, movie_id: int) -> float:
        """Predict a single user-movie rating."""
        if not self._fitted:
            raise RuntimeError("Model not fitted.")
        if user_id not in self._user_ids or movie_id not in self._movie_ids:
            return float(np.nanmean(self.ui_matrix.values))

        u_idx = np.where(self._user_ids  == user_id )[0][0]
        m_idx = np.where(self._movie_ids == movie_id)[0][0]

        if self.mode == "user":
            return self._predict_user_based(u_idx, m_idx)
        return self._predict_item_based(u_idx, m_idx)

    def _predict_user_based(self, u_idx: int, m_idx: int) -> float:
        sims     = self.sim_matrix[u_idx]
        top_idx  = np.argsort(sims)[::-1][1 : self.n_neighbors + 1]
        raw      = self.ui_matrix.values[:, m_idx]
        col_mask = ~np.isnan(raw)
        mask     = col_mask[top_idx]
        nbrs     = top_idx[mask]
        if len(nbrs) == 0:
            return float(np.nanmean(self.ui_matrix.values[u_idx]))
        w     = sims[nbrs]
        w_sum = np.abs(w).sum() + 1e-9
        base  = np.nanmean(self.ui_matrix.values[u_idx])
        delta = (w * self.norm_matrix[nbrs, m_idx]).sum() / w_sum
        return float(np.clip(base + delta, 0.5, 5.0))

    def _predict_item_based(self, u_idx: int, m_idx: int) -> float:
        sims    = self.sim_matrix[m_idx]
        top_idx = np.argsort(sims)[::-1][1 : self.n_neighbors + 1]
        raw     = self.ui_matrix.values[u_idx]
        rated   = top_idx[~np.isnan(raw[top_idx])]
        if len(rated) == 0:
            return float(np.nanmean(self.ui_matrix.values[u_idx]))
        w     = sims[rated]
        w_sum = np.abs(w).sum() + 1e-9
        return float(np.clip((w * raw[rated]).sum() / w_sum, 0.5, 5.0))

    # ── Recommend ─────────────────────────────────────────────────────────────
    def recommend(
        self,
        user_id: int,
        n:       int = 10,
        exclude_seen: bool = True,
    ) -> list[dict]:
        """
        Return top-N recommendations for a user.

        Returns
        -------
        list of dicts  { movieId, score }
        """
        if not self._fitted:
            raise RuntimeError("Model not fitted.")

        if user_id not in self._user_ids:
            # Cold-start: return globally popular items
            return self._popular_fallback(n)

        u_idx    = np.where(self._user_ids == user_id)[0][0]
        rated    = set(
            self._movie_ids[~np.isnan(self.ui_matrix.values[u_idx])]
        ) if exclude_seen else set()

        candidates = [m for m in self._movie_ids if m not in rated]
        scores = [self.predict_rating(user_id, m) for m in candidates]
        ranked = sorted(zip(candidates, scores), key=lambda x: -x[1])[:n]
        return [{"movieId": int(mid), "score": round(s, 4)} for mid, s in ranked]

    def get_similar_items(self, movie_id: int, n: int = 10) -> list[dict]:
        """Return most similar movies to a given movie (item-based only)."""
        if self.mode != "item" or not self._fitted:
            return []
        if movie_id not in self._movie_ids:
            return []
        m_idx   = np.where(self._movie_ids == movie_id)[0][0]
        sims    = self.sim_matrix[m_idx]
        top_idx = np.argsort(sims)[::-1][1: n + 1]
        return [
            {"movieId": int(self._movie_ids[i]), "similarity": round(float(sims[i]), 4)}
            for i in top_idx
        ]

    def _popular_fallback(self, n: int) -> list[dict]:
        """Cold-start: most rated (= most popular) items."""
        counts = (~np.isnan(self.ui_matrix.values)).sum(axis=0)
        top    = np.argsort(counts)[::-1][:n]
        return [
            {"movieId": int(self._movie_ids[i]), "score": round(counts[i] / counts.max(), 4)}
            for i in top
        ]


# ──────────────────────────────────────────────────────────────────────────────
# 2. Content-Based Filtering
# ──────────────────────────────────────────────────────────────────────────────

class ContentBasedFilter:
    """
    Content-based recommender using TF-IDF text features + numeric signals.
    Recommendations are computed as cosine similarity between item feature vectors.
    """

    def __init__(self):
        self.movies_df:       Optional[pd.DataFrame] = None
        self.feature_matrix:  Optional[np.ndarray]   = None
        self._movie_ids:      Optional[np.ndarray]   = None
        self._idx_to_id:      dict = {}
        self._id_to_idx:      dict = {}
        self._fitted          = False

    def fit(
        self,
        movies_df:      pd.DataFrame,
        feature_matrix: np.ndarray,
    ) -> "ContentBasedFilter":
        logger.info("Fitting content-based filter …")
        self.movies_df      = movies_df.reset_index(drop=True)
        self.feature_matrix = feature_matrix
        self._movie_ids     = movies_df["movieId"].values
        self._idx_to_id     = {i: mid for i, mid in enumerate(self._movie_ids)}
        self._id_to_idx     = {mid: i for i, mid in enumerate(self._movie_ids)}
        logger.info(f"Content filter fitted on {len(self._movie_ids)} items.")
        self._fitted = True
        return self

    def _sim_for_item(self, movie_id: int) -> np.ndarray:
        idx = self._id_to_idx[movie_id]
        vec = self.feature_matrix[idx].reshape(1, -1)
        return cosine_similarity(vec, self.feature_matrix)[0]

    def recommend(
        self,
        liked_movie_ids: list[int],
        n:              int = 10,
        exclude_ids:    list[int] = None,
    ) -> list[dict]:
        """
        Recommend items similar to the user's liked items.

        Parameters
        ----------
        liked_movie_ids : movies the user has positively interacted with
        n               : number of recommendations
        exclude_ids     : movie IDs to exclude (e.g. already seen)
        """
        if not self._fitted:
            raise RuntimeError("Model not fitted.")

        exclude  = set(exclude_ids or []) | set(liked_movie_ids)
        known    = [m for m in liked_movie_ids if m in self._id_to_idx]
        if not known:
            return self._popularity_fallback(n, exclude)

        # Average similarity across all liked items
        agg_sim = np.zeros(len(self._movie_ids))
        for mid in known:
            agg_sim += self._sim_for_item(mid)
        agg_sim /= len(known)

        # Zero out excluded items
        for mid in exclude:
            if mid in self._id_to_idx:
                agg_sim[self._id_to_idx[mid]] = 0.0

        top_idx = np.argsort(agg_sim)[::-1][:n]
        return [
            {
                "movieId":    int(self._idx_to_id[i]),
                "score":      round(float(agg_sim[i]), 4),
                "similar_to": self._most_similar_liked(i, known, agg_sim),
            }
            for i in top_idx
        ]

    def _most_similar_liked(
        self, candidate_idx: int, liked_ids: list[int], agg_sim: np.ndarray
    ) -> int:
        """Find which liked item contributed most to the candidate's score."""
        best_mid, best_s = liked_ids[0], -1.0
        for mid in liked_ids:
            s = cosine_similarity(
                self.feature_matrix[candidate_idx].reshape(1, -1),
                self.feature_matrix[self._id_to_idx[mid]].reshape(1, -1),
            )[0][0]
            if s > best_s:
                best_s, best_mid = s, mid
        return int(best_mid)

    def get_similar_movies(self, movie_id: int, n: int = 10) -> list[dict]:
        if not self._fitted or movie_id not in self._id_to_idx:
            return []
        sims    = self._sim_for_item(movie_id)
        sims[self._id_to_idx[movie_id]] = 0.0          # exclude self
        top_idx = np.argsort(sims)[::-1][:n]
        return [
            {"movieId": int(self._idx_to_id[i]), "similarity": round(float(sims[i]), 4)}
            for i in top_idx
        ]

    def _popularity_fallback(self, n: int, exclude: set) -> list[dict]:
        df = self.movies_df[~self.movies_df["movieId"].isin(exclude)]
        df = df.nlargest(n, "popularity")
        return [
            {"movieId": int(r.movieId), "score": round(r.popularity / 100, 4), "similar_to": None}
            for _, r in df.iterrows()
        ]


# ──────────────────────────────────────────────────────────────────────────────
# 3. Hybrid Recommender
# ──────────────────────────────────────────────────────────────────────────────

class HybridRecommender:
    """
    Weighted hybrid of Collaborative Filtering + Content-Based Filtering.

    Strategy
    --------
    • Known users with ≥ min_cf_ratings ratings  → weighted blend (alpha CF, 1-alpha CB)
    • Cold-start users (new / unknown)            → pure content-based + popularity boost

    Explainability
    --------------
    Every recommendation carries a 'source' tag and natural-language 'explanation'.
    """

    def __init__(
        self,
        alpha:            float = 0.6,    # CF weight  (1-alpha → content)
        min_cf_ratings:   int   = 5,
        n_neighbors:      int   = 30,
        cf_mode:          str   = "item",
    ):
        self.alpha          = alpha
        self.min_cf_ratings = min_cf_ratings
        self.cf             = CollaborativeFilter(mode=cf_mode, n_neighbors=n_neighbors)
        self.cb             = ContentBasedFilter()
        self.movies_df:     Optional[pd.DataFrame] = None
        self.ratings_df:    Optional[pd.DataFrame] = None
        self._fitted        = False

    # ── Fit ──────────────────────────────────────────────────────────────────
    def fit(
        self,
        ui_matrix:      pd.DataFrame,
        movies_df:      pd.DataFrame,
        feature_matrix: np.ndarray,
        ratings_df:     pd.DataFrame,
    ) -> "HybridRecommender":
        logger.info("Fitting Hybrid Recommender …")
        self.movies_df  = movies_df
        self.ratings_df = ratings_df
        self.cf.fit(ui_matrix)
        self.cb.fit(movies_df, feature_matrix)
        self._fitted = True
        logger.info("Hybrid Recommender ready ✓")
        return self

    # ── Recommend ─────────────────────────────────────────────────────────────
    def recommend(
        self,
        user_id:      int,
        n:            int  = 10,
        alpha_override: Optional[float] = None,
    ) -> list[dict]:
        """
        Generate top-N hybrid recommendations for a user.

        Returns
        -------
        list of dicts enriched with title, genres, score, source, explanation
        """
        if not self._fitted:
            raise RuntimeError("Model not fitted. Call .fit() first.")

        alpha         = alpha_override if alpha_override is not None else self.alpha
        user_ratings  = self._get_user_ratings(user_id)
        n_rated       = len(user_ratings)
        seen_ids      = list(user_ratings["movieId"]) if not user_ratings.empty else []
        liked_ids     = (
            user_ratings[user_ratings["rating"] >= 3.5]["movieId"].tolist()
            if not user_ratings.empty else []
        )
        is_cold_start = n_rated < self.min_cf_ratings

        if is_cold_start:
            logger.info(f"User {user_id}: cold-start path ({n_rated} ratings)")
            return self._cold_start_recommend(liked_ids, seen_ids, n)

        # ── Collaborative scores ──────────────────────────────────────────────
        cf_recs = self.cf.recommend(user_id, n=n * 3, exclude_seen=True)
        cf_map  = {r["movieId"]: r["score"] for r in cf_recs}

        # ── Content scores ────────────────────────────────────────────────────
        cb_recs = self.cb.recommend(liked_ids, n=n * 3, exclude_ids=seen_ids)
        cb_map  = {r["movieId"]: (r["score"], r.get("similar_to")) for r in cb_recs}

        # ── Merge ──────────────────────────────────────────────────────────────
        all_ids = set(cf_map) | set(cb_map)
        scored  = []
        for mid in all_ids:
            cf_s = cf_map.get(mid, 0.0)
            cb_s = cb_map.get(mid, (0.0, None))[0]
            hybrid_s = alpha * cf_s + (1 - alpha) * cb_s

            if cf_s > 0 and cb_s > 0:
                source = "hybrid"
            elif cf_s > 0:
                source = "collaborative"
            else:
                source = "content"

            scored.append({
                "movieId":    mid,
                "score":      hybrid_s,
                "cf_score":   cf_s,
                "cb_score":   cb_s,
                "source":     source,
                "similar_to": cb_map.get(mid, (None, None))[1],
            })

        scored.sort(key=lambda x: -x["score"])
        top = scored[:n]

        # ── Enrich with metadata + explanations ───────────────────────────────
        return self._enrich(top, user_id)

    def recommend_for_new_user(
        self,
        preferred_genres: list[str],
        n: int = 10,
    ) -> list[dict]:
        """
        Cold-start path for brand-new users with only genre preferences.
        Combines genre-based content filtering with global popularity.
        """
        if not self._fitted:
            raise RuntimeError("Model not fitted.")

        genre_set = set(preferred_genres)
        df = self.movies_df.copy()
        df["genre_match"] = df["genres"].apply(
            lambda g: len(genre_set & set(g.split("|")))
        )
        df["score"] = (
            df["genre_match"] * 0.5 +
            df["avg_rating"] / 5.0 * 0.3 +
            (df["popularity"] / df["popularity"].max()) * 0.2
        )
        top = df.nlargest(n, "score")
        results = []
        for _, row in top.iterrows():
            results.append({
                "movieId":     int(row["movieId"]),
                "title":       row["title"],
                "year":        int(row["year"]) if pd.notna(row["year"]) else "N/A",
                "genres":      row["genres"].replace("|", " · "),
                "director":    row.get("director", "Unknown"),
                "avg_rating":  round(float(row["avg_rating"]), 1),
                "popularity":  round(float(row["popularity"]), 1),
                "runtime_min": int(row.get("runtime_min", 0)),
                "language":    row.get("language", "English"),
                "score":       round(float(row["score"]), 4),
                "source":      "cold_start",
                "explanation": (
                    f"Matches your interest in "
                    f"**{', '.join(list(genre_set)[:3])}**. "
                    f"Highly rated ({row['avg_rating']:.1f}★) and popular."
                ),
            })
        return results

    # ── Helpers ───────────────────────────────────────────────────────────────
    def _get_user_ratings(self, user_id: int) -> pd.DataFrame:
        if self.ratings_df is None:
            return pd.DataFrame()
        return self.ratings_df[self.ratings_df["userId"] == user_id]

    def _cold_start_recommend(
        self,
        liked_ids: list[int],
        seen_ids:  list[int],
        n:         int,
    ) -> list[dict]:
        if liked_ids:
            cb_recs = self.cb.recommend(liked_ids, n=n, exclude_ids=seen_ids)
        else:
            cb_recs = self.cb._popularity_fallback(n, set(seen_ids))

        top = [
            {
                "movieId":    r["movieId"],
                "score":      r["score"],
                "cf_score":   0.0,
                "cb_score":   r["score"],
                "source":     "content",
                "similar_to": r.get("similar_to"),
            }
            for r in cb_recs
        ]
        return self._enrich(top, user_id=None)

    def _enrich(self, scored: list[dict], user_id: Optional[int]) -> list[dict]:
        """Attach movie metadata and natural-language explanations."""
        from utils import generate_explanation

        enriched = []
        for item in scored:
            mid = item["movieId"]
            row = self.movies_df[self.movies_df["movieId"] == mid]
            if row.empty:
                continue
            r = row.iloc[0]

            # Shared genres with liked movies (for explanation)
            shared_genres = []
            if item.get("similar_to") and item["similar_to"] in (
                self.movies_df["movieId"].values
            ):
                sim_row    = self.movies_df[self.movies_df["movieId"] == item["similar_to"]]
                sim_genres = set(sim_row.iloc[0]["genres"].split("|")) if not sim_row.empty else set()
                cur_genres = set(r["genres"].split("|"))
                shared_genres = list(sim_genres & cur_genres)

            similar_title = None
            if item.get("similar_to"):
                st = self.movies_df[self.movies_df["movieId"] == item["similar_to"]]
                similar_title = st.iloc[0]["title"] if not st.empty else None

            explanation = generate_explanation(
                recommended_movie=r,
                source=item["source"],
                similar_to=similar_title or "",
                score=item["score"],
                shared_genres=shared_genres,
            )

            enriched.append({
                "movieId":     int(mid),
                "title":       r.get("title", f"Movie {mid}"),
                "year":        int(r.get("year", 0)) if pd.notna(r.get("year")) else "N/A",
                "genres":      r.get("genres", "").replace("|", " · "),
                "director":    r.get("director", "Unknown"),
                "avg_rating":  round(float(r.get("avg_rating", 0)), 1),
                "popularity":  round(float(r.get("popularity", 0)), 1),
                "runtime_min": int(r.get("runtime_min", 0)) if pd.notna(r.get("runtime_min")) else 0,
                "language":    r.get("language", "English"),
                "score":       round(item["score"], 4),
                "cf_score":    round(item.get("cf_score", 0.0), 4),
                "cb_score":    round(item.get("cb_score", 0.0), 4),
                "source":      item["source"],
                "explanation": explanation,
            })
        return enriched


# ──────────────────────────────────────────────────────────────────────────────
# 4. Model Persistence
# ──────────────────────────────────────────────────────────────────────────────

MODEL_PATH = MODELS_DIR / "hybrid_recommender.joblib"


def save_model(model: HybridRecommender, path: Path = MODEL_PATH) -> None:
    """Persist the fitted model to disk using joblib."""
    joblib.dump(model, path, compress=3)
    size_mb = os.path.getsize(path) / 1e6
    logger.info(f"Model saved → {path}  ({size_mb:.1f} MB)")


def load_model(path: Path = MODEL_PATH) -> HybridRecommender:
    """Load a previously saved model from disk."""
    if not path.exists():
        raise FileNotFoundError(f"No model found at {path}")
    model = joblib.load(path)
    logger.info(f"Model loaded from {path}")
    return model


def train_and_save(data: dict) -> HybridRecommender:
    """
    Convenience function: fit HybridRecommender on preprocessed data dict
    (as returned by data_processing.run_pipeline()) and save to disk.
    """
    model = HybridRecommender(alpha=0.6, min_cf_ratings=5, cf_mode="item")
    model.fit(
        ui_matrix      = data["ui_matrix"],
        movies_df      = data["movies_df"],
        feature_matrix = data["feature_matrix"],
        ratings_df     = data["train_df"],
    )
    save_model(model)
    return model


# ──────────────────────────────────────────────────────────────────────────────
# CLI entry-point
# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from data_processing import run_pipeline
    from utils import evaluate_model

    print("🔧 Running full preprocessing pipeline …")
    data = run_pipeline()

    print("🤖 Training Hybrid Recommender …")
    model = train_and_save(data)

    print("\n📊 Evaluating on test set …")
    results = evaluate_model(model, data["test_df"], k=10)
    for metric, value in results.items():
        print(f"  {metric}: {value}")

    print("\n🎬 Sample recommendations for user 1:")
    recs = model.recommend(1, n=5)
    for r in recs:
        print(f"  [{r['source']:14s}] {r['title']:<40s}  ★{r['avg_rating']}  score={r['score']}")
