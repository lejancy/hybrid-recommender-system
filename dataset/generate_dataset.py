"""
Dataset Generator for Hybrid Recommendation System
Generates synthetic but realistic movie ratings and metadata datasets
simulating ~10,000 users, 2,000 movies, 500,000+ interactions
"""

import pandas as pd
import numpy as np
import random
import json
from datetime import datetime, timedelta

random.seed(42)
np.random.seed(42)

# ─────────────────────────────────────────────
# Movie metadata
# ─────────────────────────────────────────────
GENRES = [
    "Action", "Adventure", "Animation", "Comedy", "Crime",
    "Documentary", "Drama", "Fantasy", "Horror", "Mystery",
    "Romance", "Sci-Fi", "Thriller", "Western", "Musical"
]

DIRECTORS = [
    "Christopher Nolan", "Steven Spielberg", "Martin Scorsese", "Ridley Scott",
    "James Cameron", "David Fincher", "Quentin Tarantino", "Denis Villeneuve",
    "Alfonso Cuarón", "Guillermo del Toro", "Peter Jackson", "Wes Anderson",
    "Sofia Coppola", "Bong Joon-ho", "Darren Aronofsky", "Paul Thomas Anderson",
    "Coen Brothers", "Kathryn Bigelow", "Ari Aster", "Jordan Peele"
]

ACTORS = [
    "Leonardo DiCaprio", "Meryl Streep", "Tom Hanks", "Cate Blanchett",
    "Denzel Washington", "Natalie Portman", "Brad Pitt", "Viola Davis",
    "Christian Bale", "Emma Stone", "Ryan Gosling", "Lupita Nyong'o",
    "Joaquin Phoenix", "Jennifer Lawrence", "Idris Elba", "Saoirse Ronan",
    "Mahershala Ali", "Tilda Swinton", "Oscar Isaac", "Zendaya"
]

MOVIE_TITLE_TEMPLATES = [
    "The {adj} {noun}", "{noun} of {place}", "Dark {noun}", "The Last {noun}",
    "{name}'s {noun}", "Beyond the {noun}", "Into the {adj} {noun}",
    "The {noun} Chronicles", "{adj} {noun}s", "Rise of the {noun}",
    "Fall of {place}", "The {noun} Effect", "{noun} Storm", "Lost {noun}",
    "Hidden {noun}s", "The {adj} Truth", "{noun} Protocol", "Code {noun}",
    "Project {noun}", "Operation {noun}"
]

ADJS = ["Hidden", "Lost", "Dark", "Last", "Final", "Silent", "Ancient", "Infinite",
        "Broken", "Golden", "Steel", "Crimson", "Hollow", "Forgotten", "Electric"]
NOUNS = ["Kingdom", "Shadow", "Phoenix", "Storm", "Horizon", "Legend", "Signal",
         "Protocol", "Echo", "Relic", "Guardian", "Archive", "Cipher", "Pulse", "Veil"]
PLACES = ["Tomorrow", "Darkness", "Stars", "the Void", "the Deep", "Eternity",
          "Time", "Shadows", "the Abyss", "the Future"]
NAMES = ["Morgan", "Alex", "Carter", "Riley", "Jordan", "Quinn", "Avery", "Blake"]


def generate_movie_title():
    template = random.choice(MOVIE_TITLE_TEMPLATES)
    return template.format(
        adj=random.choice(ADJS),
        noun=random.choice(NOUNS),
        place=random.choice(PLACES),
        name=random.choice(NAMES)
    )


def generate_movies(n=2000):
    movies = []
    used_titles = set()
    for movie_id in range(1, n + 1):
        title = generate_movie_title()
        while title in used_titles:
            title = generate_movie_title()
            title += f" {random.randint(2, 3)}"  # sequel marker
        used_titles.add(title)

        year = random.randint(1980, 2024)
        num_genres = random.choices([1, 2, 3], weights=[0.3, 0.5, 0.2])[0]
        movie_genres = "|".join(random.sample(GENRES, num_genres))
        director = random.choice(DIRECTORS)
        cast = "|".join(random.sample(ACTORS, random.randint(2, 4)))
        avg_rating = round(random.gauss(3.5, 0.8), 1)
        avg_rating = max(1.0, min(5.0, avg_rating))
        popularity = round(abs(random.gauss(50, 30)), 1)
        budget_m = round(random.uniform(1, 300), 1)
        runtime = random.randint(75, 210)
        language = random.choices(
            ["English", "French", "Spanish", "Korean", "Japanese", "Hindi"],
            weights=[0.65, 0.07, 0.08, 0.07, 0.07, 0.06]
        )[0]

        # Generate a short description
        genre_list = movie_genres.split("|")
        description = (
            f"A {genre_list[0].lower()} film directed by {director}, "
            f"starring {cast.split('|')[0]}. "
            f"Released in {year}, this {runtime}-minute feature explores themes of "
            f"{'redemption and justice' if 'Drama' in genre_list else 'survival and adventure'}."
        )

        movies.append({
            "movieId": movie_id,
            "title": title,
            "year": year,
            "genres": movie_genres,
            "director": director,
            "cast": cast,
            "avg_rating": avg_rating,
            "popularity": popularity,
            "budget_million": budget_m,
            "runtime_min": runtime,
            "language": language,
            "description": description
        })

    return pd.DataFrame(movies)


def generate_users(n=10000):
    users = []
    for user_id in range(1, n + 1):
        age_group = random.choices(
            ["18-24", "25-34", "35-44", "45-54", "55+"],
            weights=[0.2, 0.3, 0.25, 0.15, 0.1]
        )[0]
        preferred_genres = "|".join(random.sample(GENRES, random.randint(2, 5)))
        join_date = datetime(2015, 1, 1) + timedelta(days=random.randint(0, 3285))
        activity_level = random.choices(
            ["low", "medium", "high"],
            weights=[0.3, 0.5, 0.2]
        )[0]
        users.append({
            "userId": user_id,
            "age_group": age_group,
            "preferred_genres": preferred_genres,
            "join_date": join_date.strftime("%Y-%m-%d"),
            "activity_level": activity_level
        })
    return pd.DataFrame(users)


def generate_ratings(movies_df, users_df, target_ratings=500000):
    """
    Simulate realistic rating distributions:
    - Power law: popular movies get more ratings
    - Users rate movies aligned with their preferred genres more generously
    - Active users rate more movies
    """
    movie_ids = movies_df["movieId"].values
    user_ids = users_df["userId"].values

    # Popularity-weighted movie sampling
    popularity_weights = movies_df["popularity"].values
    movie_weights = popularity_weights / popularity_weights.sum()

    # Activity-level user ratings count
    activity_map = {"low": 10, "medium": 50, "high": 200}
    ratings = []

    print(f"Generating ~{target_ratings:,} ratings...")
    for _, user_row in users_df.iterrows():
        uid = user_row["userId"]
        base_count = activity_map[user_row["activity_level"]]
        n_ratings = max(5, int(np.random.poisson(base_count)))
        rated_movies = np.random.choice(
            movie_ids, size=min(n_ratings, len(movie_ids)),
            replace=False, p=movie_weights
        )
        user_genres = set(user_row["preferred_genres"].split("|"))

        for mid in rated_movies:
            movie_row = movies_df[movies_df["movieId"] == mid].iloc[0]
            movie_genres = set(movie_row["genres"].split("|"))
            genre_overlap = len(user_genres & movie_genres)

            # Rating influenced by genre match and movie avg rating
            base_rating = movie_row["avg_rating"]
            genre_bonus = genre_overlap * 0.15
            noise = np.random.normal(0, 0.5)
            rating = base_rating + genre_bonus + noise
            rating = round(max(0.5, min(5.0, rating)) * 2) / 2  # half-star steps

            ts = datetime(2015, 1, 1) + timedelta(days=random.randint(0, 3285))
            ratings.append({
                "userId": uid,
                "movieId": int(mid),
                "rating": rating,
                "timestamp": ts.strftime("%Y-%m-%d")
            })

        if uid % 1000 == 0:
            print(f"  Processed {uid:,} users...")

    return pd.DataFrame(ratings)


if __name__ == "__main__":
    print("🎬 Generating movie dataset...")
    movies_df = generate_movies(2000)
    movies_df.to_csv("movies.csv", index=False)
    print(f"  ✅ Saved {len(movies_df):,} movies → movies.csv")

    print("👤 Generating user dataset...")
    users_df = generate_users(10000)
    users_df.to_csv("users.csv", index=False)
    print(f"  ✅ Saved {len(users_df):,} users → users.csv")

    print("⭐ Generating ratings dataset (this may take a moment)...")
    ratings_df = generate_ratings(movies_df, users_df)
    ratings_df.to_csv("ratings.csv", index=False)
    print(f"  ✅ Saved {len(ratings_df):,} ratings → ratings.csv")

    print("\n📊 Dataset Summary:")
    print(f"  Movies:  {len(movies_df):,}")
    print(f"  Users:   {len(users_df):,}")
    print(f"  Ratings: {len(ratings_df):,}")
    print(f"  Density: {len(ratings_df) / (len(movies_df) * len(users_df)) * 100:.3f}%")
    print(f"  Avg ratings/user: {len(ratings_df)/len(users_df):.1f}")
