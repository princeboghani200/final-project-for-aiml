import json
import math
import os
from typing import List, Dict, Any, Tuple, Optional

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from services.omdb_client import OMDbClient


AVAILABLE_GENRES = {
    "Action",
    "Adventure",
    "Animation",
    "Biography",
    "Comedy",
    "Crime",
    "Documentary",
    "Drama",
    "Family",
    "Fantasy",
    "Film-Noir",
    "History",
    "Horror",
    "Music",
    "Musical",
    "Mystery",
    "Romance",
    "Sci-Fi",
    "Sport",
    "Thriller",
    "War",
    "Western",
}


def normalize_movie(d: Dict[str, Any]) -> Dict[str, Any]:
    genres = [g.strip() for g in (d.get("Genre") or "").split(",") if g.strip()]
    actors = [a.strip() for a in (d.get("Actors") or "").split(",") if a.strip()]
    director = d.get("Director") or ""
    try:
        rating = float(d.get("imdbRating")) if d.get("imdbRating") not in (None, "N/A") else np.nan
    except Exception:
        rating = np.nan
    year = None
    try:
        year = int((d.get("Year") or "0").split("–")[0].strip())
    except Exception:
        year = None
    metascore = None
    try:
        metascore = float(d.get("Metascore")) if d.get("Metascore") not in (None, "N/A") else np.nan
    except Exception:
        metascore = np.nan
    return {
        "imdbID": d.get("imdbID"),
        "Title": d.get("Title"),
        "Year": year,
        "imdbRating": rating,
        "imdbVotes": d.get("imdbVotes") or "",
        "Genres": ", ".join(genres),
        "Actors": ", ".join(actors),
        "Director": director,
        "Writer": d.get("Writer") or "",
        "Language": d.get("Language") or "",
        "Country": d.get("Country") or "",
        "Awards": d.get("Awards") or "",
        "Metascore": metascore,
        "BoxOffice": d.get("BoxOffice") or "",
        "Production": d.get("Production") or "",
        "Plot": d.get("Plot") or "",
        "Poster": d.get("Poster") or "",
        "Runtime": d.get("Runtime") or "",
    }


def ensure_catalog(
    client: OMDbClient,
    catalog_path: str,
    pages_per_token: int = 8,
    use_extended_tokens: bool = False,
    include_curated_seed: bool = False,
    uploaded_titles: Optional[List[str]] = None,
) -> Tuple[int, int]:
    """
    Ensure a catalog exists. If file exists, append new movies discovered; else create.
    Returns (num_new_added, total_after).
    """
    os.makedirs(os.path.dirname(catalog_path), exist_ok=True)
    existing: Dict[str, Dict[str, Any]] = {}
    if os.path.exists(catalog_path):
        try:
            with open(catalog_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            for item in data:
                existing[item["imdbID"]] = item
        except Exception:
            existing = {}

    base_tokens = ["the", "love", "man", "woman", "war", "day", "night", "life", "death", "story", "dark", "light"]
    extended_tokens = [
        "time", "world", "city", "king", "queen", "blood", "new", "last", "first", "final",
        "american", "london", "paris", "tokyo", "home", "family", "dream", "river", "road",
        "black", "white", "red", "blue", "gold", "moon", "star", "sun"
    ]
    tokens = base_tokens + (extended_tokens if use_extended_tokens else [])

    curated_seed = []
    if include_curated_seed:
        curated_seed = [
            "The Shawshank Redemption", "The Godfather", "The Dark Knight", "Pulp Fiction",
            "The Lord of the Rings: The Return of the King", "Fight Club", "Forrest Gump",
            "Inception", "The Matrix", "Goodfellas", "Se7en", "Interstellar", "City of God",
            "Spirited Away", "Saving Private Ryan", "The Green Mile", "Parasite",
            "Whiplash", "Gladiator", "The Prestige", "The Departed", "The Lion King",
            "Back to the Future", "Terminator 2: Judgment Day", "Alien", "The Silence of the Lambs",
            "Casablanca", "Psycho", "2001: A Space Odyssey", "Apocalypse Now", "Django Unchained",
            "The Usual Suspects", "The Pianist", "The Intouchables", "Léon: The Professional",
            "American Beauty", "Amélie", "Oldboy", "Coco", "WALL·E", "Toy Story", "Up",
        ]

    if uploaded_titles:
        curated_seed.extend([t for t in uploaded_titles if t and t.strip()])

    harvested = client.harvest_catalog(
        pages_per_token=pages_per_token,
        tokens=tokens,
        seed_titles=curated_seed,
        year_range=None,
    )
    new_count = 0
    for raw in harvested:
        norm = normalize_movie(raw)
        if not norm.get("imdbID") or pd.isna(norm.get("imdbRating")):
            continue
        # modest quality filter
        if norm["imdbRating"] and norm["imdbRating"] >= 6.0:
            if norm["imdbID"] not in existing:
                existing[norm["imdbID"]] = norm
                new_count += 1

    all_movies = list(existing.values())
    with open(catalog_path, "w", encoding="utf-8") as f:
        json.dump(all_movies, f, ensure_ascii=False, indent=2)
    return new_count, len(all_movies)


def _preference_score(row: pd.Series, pref_genres: List[str], pref_actors: List[str], pref_directors: List[str]) -> float:
    score = 0.0
    # genres match
    if pref_genres:
        movie_genres = {g.strip().lower() for g in row.get("Genres", "").split(",") if g.strip()}
        want = {g.lower() for g in pref_genres}
        score += len(movie_genres & want) / max(1.0, float(len(want)))
    # actors match
    if pref_actors:
        movie_actors = {a.strip().lower() for a in row.get("Actors", "").split(",") if a.strip()}
        want_a = {a.lower() for a in pref_actors}
        score += len(movie_actors & want_a) / max(1.0, float(len(want_a)))
    # directors match
    if pref_directors:
        movie_dir = {d.strip().lower() for d in row.get("Director", "").split(",") if d.strip()}
        want_d = {d.lower() for d in pref_directors}
        score += len(movie_dir & want_d) / max(1.0, float(len(want_d)))
    # normalize: each component max 1, there are up to 3 components
    return min(score, 3.0) / 3.0


def compute_recommendations(
    df: pd.DataFrame,
    preferred_genres: List[str],
    preferred_actors: List[str],
    preferred_directors: List[str],
    num_recommendations: int = 10,
    imdb_weight: float = 0.7,
    preference_weight: float = 0.3,
) -> pd.DataFrame:
    if df.empty:
        return df
    work = df.copy()
    work["imdbRating"] = pd.to_numeric(work["imdbRating"], errors="coerce")
    work = work.dropna(subset=["imdbRating"])
    # scale imdb rating to 0..1
    work["imdb_norm"] = work["imdbRating"] / 10.0
    work["pref_match"] = work.apply(
        lambda r: _preference_score(r, preferred_genres, preferred_actors, preferred_directors),
        axis=1,
    )
    alpha = max(0.0, min(1.0, imdb_weight))
    beta = max(0.0, min(1.0, preference_weight))
    if alpha + beta == 0:
        alpha, beta = 0.7, 0.3
    # normalize weights
    s = alpha + beta
    alpha /= s
    beta /= s
    work["Score"] = alpha * work["imdb_norm"] + beta * work["pref_match"]
    work = work.sort_values(["Score", "imdbRating"], ascending=False)
    return work.head(num_recommendations).reset_index(drop=True)


def _build_tfidf(df: pd.DataFrame) -> Tuple[TfidfVectorizer, np.ndarray]:
    texts = (df["Plot"].fillna("") + " " + df["Genres"].fillna(""))
    vectorizer = TfidfVectorizer(min_df=3, stop_words="english")
    matrix = vectorizer.fit_transform(texts)
    return vectorizer, matrix


def find_similar_movies(df: pd.DataFrame, base_title: str, top_k: int = 10) -> pd.DataFrame:
    if df.empty:
        return df
    df = df.reset_index(drop=True)
    vectorizer, matrix = _build_tfidf(df)
    try:
        idx = int(df.index[df["Title"] == base_title][0])
    except Exception:
        return pd.DataFrame()
    sims = cosine_similarity(matrix[idx], matrix).flatten()
    df_copy = df.copy()
    df_copy["Similarity"] = sims
    df_copy = df_copy.sort_values(["Similarity", "imdbRating"], ascending=False)
    # exclude the same movie
    df_copy = df_copy[df_copy["Title"] != base_title]
    return df_copy.head(top_k).reset_index(drop=True)


def top_movies_by_genre(df: pd.DataFrame, genre: str, top_k: int = 15) -> pd.DataFrame:
    if df.empty:
        return df
    mask = df["Genres"].str.contains(genre, case=False, na=False)
    sub = df[mask].copy()
    sub["imdbRating"] = pd.to_numeric(sub["imdbRating"], errors="coerce")
    sub = sub.dropna(subset=["imdbRating"])
    return sub.sort_values("imdbRating", ascending=False).head(top_k).reset_index(drop=True)


