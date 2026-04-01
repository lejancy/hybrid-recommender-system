"""
data_processing.py
──────────────────
Handles dataset ingestion, cleaning, feature engineering, and
train/test splitting for the Hybrid Recommendation System.

Author : Hybrid RecSys Project
Version: 1.0.0
"""

import os
import logging
import warnings
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, MultiLabelBinarizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────────────────────
DATASET_DIR = os.path.join(os.path.dirname(__file__), "dataset")
RATINGS_FILE = os.path.join(DATASET_DIR, "ratings.csv")
MOVIES_FILE  = os.path.join(DATASET_DIR, "movies.csv")
USERS_FILE   = os.path.join(DATASET_DIR, "users.csv")

MIN_RATINGS_PER_USER  = 5     # cold-start threshold
MIN_RATINGS_PER_MOVIE = 3


# ──────────────────────────────────────────────────────────────────────────────
# Data Loading
# ──────────────────────────────────────────────────────────────────────────────
def load_data(
    ratings_path: str = RATINGS_FILE,
    movies_path:  str = MOVIES_FILE,
    users_path:   str = USERS_FILE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load the three CSVs and perform basic type coercions.

    Returns
    -------
    ratings_df, movies_df, users_df
    """
    logger.info("Loading datasets …")

    ratings_df = pd.read_csv(ratings_path)
    movies_df  = pd.read_csv(movies_path)
    users_df   = pd.read_csv(users_path)

    # Coerce types
    ratings_df["userId"]  = ratings_df["userId"].astype(int)
    ratings_df["movieId"] = ratings_df["movieId"].astype(int)
    ratings_df["rating"]  = ratings_df["rating"].astype(float)

    movies_df["movieId"]    = movies_df["movieId"].astype(int)
    movies_df["year"]       = pd.to_numeric(movies_df["year"], errors="coerce")
    movies_df["avg_rating"] = pd.to_numeric(movies_df["avg_rating"], errors="coerce")
    movies_df["popularity"] = pd.to_numeric(movies_df["popularity"], errors="coerce")
    movies_df["runtime_min"]= pd.to_numeric(movies_df["runtime_min"], errors="coerce")

    users_df["userId"] = users_df["userId"].astype(int)

    logger.info(
        f"Loaded — ratings: {len(ratings_df):,} | "
        f"movies: {len(movies_df):,} | users: {len(users_df):,}"
    )
    return ratings_df, movies_df, users_df


# ──────────────────────────────────────────────────────────────────────────────
# Cleaning
# ──────────────────────────────────────────────────────────────────────────────
def clean_data(
    ratings_df: pd.DataFrame,
    movies_df:  pd.DataFrame,
    users_df:   pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Remove duplicates, handle missing values, clip outliers,
    and filter low-activity users/items.
    """
    logger.info("Cleaning data …")

    # ── Ratings ──────────────────────────────────────────────────────────────
    ratings_df = ratings_df.drop_duplicates(subset=["userId", "movieId"])
    ratings_df = ratings_df.dropna(subset=["userId", "movieId", "rating"])
    ratings_df["rating"] = ratings_df["rating"].clip(0.5, 5.0)

    # Filter sparse users / items
    user_counts  = ratings_df["userId"].value_counts()
    movie_counts = ratings_df["movieId"].value_counts()
    valid_users  = user_counts[user_counts  >= MIN_RATINGS_PER_USER].index
    valid_movies = movie_counts[movie_counts >= MIN_RATINGS_PER_MOVIE].index
    ratings_df   = ratings_df[
        ratings_df["userId"].isin(valid_users) &
        ratings_df["movieId"].isin(valid_movies)
    ].reset_index(drop=True)

    # ── Movies ────────────────────────────────────────────────────────────────
    movies_df = movies_df.drop_duplicates(subset=["movieId"])
    movies_df["year"]        = movies_df["year"].fillna(movies_df["year"].median())
    movies_df["avg_rating"]  = movies_df["avg_rating"].fillna(movies_df["avg_rating"].mean())
    movies_df["popularity"]  = movies_df["popularity"].fillna(0.0)
    movies_df["runtime_min"] = movies_df["runtime_min"].fillna(movies_df["runtime_min"].median())
    movies_df["genres"]      = movies_df["genres"].fillna("Unknown")
    movies_df["director"]    = movies_df["director"].fillna("Unknown")
    movies_df["cast"]        = movies_df["cast"].fillna("")
    movies_df["description"] = movies_df["description"].fillna("")
    movies_df["language"]    = movies_df["language"].fillna("English")

    # Keep only movies that appear in ratings
    movies_df = movies_df[movies_df["movieId"].isin(ratings_df["movieId"].unique())]

    # ── Users ─────────────────────────────────────────────────────────────────
    users_df = users_df.drop_duplicates(subset=["userId"])
    users_df["preferred_genres"] = users_df["preferred_genres"].fillna("Drama")
    users_df["activity_level"]   = users_df["activity_level"].fillna("medium")

    logger.info(
        f"After cleaning — ratings: {len(ratings_df):,} | "
        f"movies: {len(movies_df):,} | users: {len(users_df):,}"
    )
    return ratings_df, movies_df, users_df


# ──────────────────────────────────────────────────────────────────────────────
# Feature Engineering
# ──────────────────────────────────────────────────────────────────────────────
def build_content_features(movies_df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """
    Build rich content features for content-based filtering.

    Returns
    -------
    movies_df   : original DF with added numeric columns
    feature_matrix : (n_movies, n_features) array suitable for cosine similarity
    """
    logger.info("Building content features …")
    df = movies_df.copy()

    # ── TF-IDF on combined text ───────────────────────────────────────────────
    df["text_soup"] = (
        df["genres"].str.replace("|", " ", regex=False) + " " +
        df["director"].str.replace(" ", "_") + " " +
        df["cast"].str.replace("|", " ", regex=False).str.replace(" ", "_") + " " +
        df["description"].fillna("") + " " +
        df["language"]
    )
    tfidf = TfidfVectorizer(max_features=300, stop_words="english", ngram_range=(1, 2))
    tfidf_matrix = tfidf.fit_transform(df["text_soup"]).toarray()

    # ── Numeric features ──────────────────────────────────────────────────────
    scaler = MinMaxScaler()
    numeric_cols = ["year", "avg_rating", "popularity", "runtime_min"]
    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())
    numeric_features = scaler.fit_transform(df[numeric_cols])

    # ── Genre one-hot ─────────────────────────────────────────────────────────
    mlb = MultiLabelBinarizer()
    genre_lists = df["genres"].str.split("|")
    genre_matrix = mlb.fit_transform(genre_lists).astype(float)
    # Weight genres more heavily
    genre_matrix *= 3.0

    # ── Combine ───────────────────────────────────────────────────────────────
    feature_matrix = np.hstack([tfidf_matrix, numeric_features, genre_matrix])

    logger.info(
        f"Content feature matrix: {feature_matrix.shape[0]} movies × "
        f"{feature_matrix.shape[1]} features"
    )
    return df, feature_matrix, tfidf, mlb, scaler


def build_user_item_matrix(ratings_df: pd.DataFrame) -> pd.DataFrame:
    """
    Pivot ratings into a (users × movies) matrix.
    Missing values remain NaN (not zero) to distinguish 'not rated' from '0'.
    """
    logger.info("Building user-item matrix …")
    matrix = ratings_df.pivot_table(
        index="userId", columns="movieId", values="rating"
    )
    sparsity = 1 - (matrix.notna().sum().sum() / matrix.size)
    logger.info(
        f"User-item matrix: {matrix.shape[0]} users × {matrix.shape[1]} items "
        f"({sparsity*100:.1f}% sparse)"
    )
    return matrix


# ──────────────────────────────────────────────────────────────────────────────
# Train / Test Split
# ──────────────────────────────────────────────────────────────────────────────
def temporal_train_test_split(
    ratings_df: pd.DataFrame,
    test_size:  float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Hold out the last `test_size` fraction of each user's ratings as test data.
    Falls back to random split when no timestamp is available.
    """
    logger.info(f"Splitting train/test (test_size={test_size}) …")

    if "timestamp" in ratings_df.columns:
        ratings_df = ratings_df.sort_values(["userId", "timestamp"])
        test_rows  = (
            ratings_df.groupby("userId")
            .tail(max(1, int(ratings_df.groupby("userId").size().mean() * test_size)))
        )
        train_df = ratings_df.drop(test_rows.index)
        test_df  = test_rows
    else:
        train_df, test_df = train_test_split(
            ratings_df, test_size=test_size, random_state=random_state
        )

    logger.info(f"Train: {len(train_df):,}  |  Test: {len(test_df):,}")
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


# ──────────────────────────────────────────────────────────────────────────────
# EDA helpers
# ──────────────────────────────────────────────────────────────────────────────
def get_eda_stats(
    ratings_df: pd.DataFrame,
    movies_df:  pd.DataFrame,
    users_df:   pd.DataFrame,
) -> dict:
    """Return a dictionary of key EDA statistics."""
    stats = {
        "n_ratings":      len(ratings_df),
        "n_users":        ratings_df["userId"].nunique(),
        "n_movies":       ratings_df["movieId"].nunique(),
        "avg_rating":     round(ratings_df["rating"].mean(), 3),
        "rating_std":     round(ratings_df["rating"].std(), 3),
        "rating_dist":    ratings_df["rating"].value_counts().sort_index().to_dict(),
        "ratings_per_user_mean": round(
            ratings_df.groupby("userId").size().mean(), 1
        ),
        "ratings_per_movie_mean": round(
            ratings_df.groupby("movieId").size().mean(), 1
        ),
        "sparsity_pct":   round(
            (1 - len(ratings_df) /
             (ratings_df["userId"].nunique() * ratings_df["movieId"].nunique())) * 100, 2
        ),
        "top_genres":     (
            movies_df["genres"]
            .str.split("|").explode()
            .value_counts().head(10).to_dict()
        ),
        "year_dist":      (
            movies_df["year"].dropna()
            .apply(lambda y: f"{int(y)//10*10}s")
            .value_counts().sort_index().to_dict()
        ),
        "activity_dist":  (
            users_df["activity_level"].value_counts().to_dict()
            if "activity_level" in users_df.columns else {}
        ),
    }
    return stats


# ──────────────────────────────────────────────────────────────────────────────
# Pipeline entry-point
# ──────────────────────────────────────────────────────────────────────────────
def run_pipeline() -> dict:
    """
    Full preprocessing pipeline.  Returns a dict with all processed artefacts.
    """
    raw_ratings, raw_movies, raw_users = load_data()
    ratings_df, movies_df, users_df     = clean_data(raw_ratings, raw_movies, raw_users)
    train_df, test_df                    = temporal_train_test_split(ratings_df)
    ui_matrix                            = build_user_item_matrix(train_df)
    movies_df, feat_matrix, tfidf, mlb, scaler = build_content_features(movies_df)
    eda_stats                            = get_eda_stats(ratings_df, movies_df, users_df)

    return {
        "ratings_df":     ratings_df,
        "movies_df":      movies_df,
        "users_df":       users_df,
        "train_df":       train_df,
        "test_df":        test_df,
        "ui_matrix":      ui_matrix,
        "feature_matrix": feat_matrix,
        "tfidf":          tfidf,
        "mlb":            mlb,
        "scaler":         scaler,
        "eda_stats":      eda_stats,
    }


if __name__ == "__main__":
    artefacts = run_pipeline()
    stats = artefacts["eda_stats"]
    print("\n📊 EDA Summary")
    print(f"  Ratings  : {stats['n_ratings']:,}")
    print(f"  Users    : {stats['n_users']:,}")
    print(f"  Movies   : {stats['n_movies']:,}")
    print(f"  Avg ★    : {stats['avg_rating']}")
    print(f"  Sparsity : {stats['sparsity_pct']}%")
    print(f"  Top genres: {list(stats['top_genres'].keys())[:5]}")
