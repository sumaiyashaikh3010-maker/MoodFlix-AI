"""
Content-based movie recommendation engine for MoodFlix AI.

This module uses:
- Pandas to load and validate data/movies.csv
- Scikit-learn TfidfVectorizer to convert movie text into numerical vectors
- Scikit-learn cosine_similarity to rank movies by how closely they match
  a detected mood

All 7 standardized MoodFlix emotions are supported:
    happy, sad, angry, fear, surprise, disgust, neutral
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Build the path relative to this file so it works from any working directory.
DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "movies.csv"

# Required columns that must exist in data/movies.csv.
REQUIRED_COLUMNS = [
    "movie_id",
    "title",
    "genres",
    "overview",
    "mood_tags",
    "primary_mood",
    "release_year",
    "rating",
    "poster_file",
]

# Mood query profiles expand each single emotion label into related
# genre and tone words so TF-IDF + cosine similarity can match richer themes.
MOOD_QUERIES: Dict[str, str] = {
    "happy": "happy joyful uplifting feelgood comedy adventure heartwarming inspiring",
    "sad": "sad emotional heartfelt drama grief somber hopeful comforting",
    "angry": "angry action revenge intense thriller cathartic fierce justice",
    "fear": "fear horror suspense thriller eerie supernatural psychological survival",
    "surprise": "surprise mystery twist mindbending scifi clever shocking",
    "disgust": "disgust satire dark cynical gritty crime psychological disturbing",
    "neutral": "neutral scifi history biography survival reflective clever drama",
}

# Simple module-level cache so the CSV is loaded and vectorized only once.
_cached_movies_df: Optional[pd.DataFrame] = None
_cached_vectorizer: Optional[TfidfVectorizer] = None
_cached_tfidf_matrix = None


def load_movies(csv_path: Path = DATA_PATH) -> pd.DataFrame:
    """
    Load and validate the movie dataset from a CSV file.

    Args:
        csv_path (Path): Path to the movies CSV file. Defaults to data/movies.csv.

    Returns:
        pd.DataFrame: Validated DataFrame with a 'combined_features' column.

    Raises:
        FileNotFoundError: If the CSV file does not exist.
        ValueError: If the dataset is empty or missing required columns.
    """
    if not csv_path.is_file():
        raise FileNotFoundError(
            f"Movie dataset not found at '{csv_path}'. "
            "Please make sure data/movies.csv exists."
        )

    df = pd.read_csv(csv_path)

    if df.empty:
        raise ValueError(
            f"Movie dataset at '{csv_path}' is empty. "
            "Please add movie rows before requesting recommendations."
        )

    missing_columns = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_columns:
        raise ValueError(
            f"Movie dataset is missing required columns: {missing_columns}"
        )

    # Fill missing text values with empty strings so string concatenation never fails.
    text_columns = ["genres", "overview", "mood_tags", "primary_mood"]
    for col in text_columns:
        df[col] = df[col].fillna("").astype(str)

    # Combine key text fields into one searchable profile per movie.
    df["combined_features"] = (
        df["genres"]
        + " "
        + df["overview"]
        + " "
        + df["mood_tags"]
        + " "
        + df["primary_mood"]
    )

    return df


def _safe_int(value: object) -> Optional[int]:
    """
    Safely convert a value to int, returning None if missing or invalid.

    Boolean values are also rejected because bool is a subclass of int in Python.
    """
    if isinstance(value, bool) or pd.isna(value):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _prepare_model(
    csv_path: Path = DATA_PATH,
) -> Tuple[pd.DataFrame, TfidfVectorizer, object]:
    """
    Load the dataset and fit the TF-IDF vectorizer (cached after the first call).
    """
    global _cached_movies_df, _cached_vectorizer, _cached_tfidf_matrix

    if (
        csv_path == DATA_PATH
        and _cached_movies_df is not None
        and _cached_vectorizer is not None
        and _cached_tfidf_matrix is not None
    ):
        return _cached_movies_df, _cached_vectorizer, _cached_tfidf_matrix

    movies_df = load_movies(csv_path)

    # Guard against datasets where every combined text field is blank.
    if movies_df["combined_features"].str.strip().eq("").all():
        raise ValueError(
            "Movie dataset contains no usable text for TF-IDF vectorization."
        )

    # stop_words="english" removes common filler words like "the", "and", "is"
    # so meaningful words like "comedy", "thriller", and "uplifting" stand out.
    vectorizer = TfidfVectorizer(stop_words="english")
    try:
        tfidf_matrix = vectorizer.fit_transform(movies_df["combined_features"])
    except ValueError as exc:
        raise ValueError(
            f"TF-IDF vocabulary is empty for dataset '{csv_path}': {exc}"
        ) from exc

    if len(vectorizer.vocabulary_) == 0:
        raise ValueError(
            f"TF-IDF vocabulary is empty for dataset '{csv_path}'."
        )

    if csv_path == DATA_PATH:
        _cached_movies_df = movies_df
        _cached_vectorizer = vectorizer
        _cached_tfidf_matrix = tfidf_matrix

    return movies_df, vectorizer, tfidf_matrix


def recommend_movies(
    mood: str,
    top_n: int = 5,
    csv_path: Path = DATA_PATH,
) -> List[Dict[str, object]]:
    """
    Recommend movies that best match a given standardized mood.

    Args:
        mood (str): One of happy, sad, angry, fear, surprise, disgust, neutral.
        top_n (int): Maximum number of movies to return (default: 5).
        csv_path (Path): Optional path to a custom CSV dataset.

    Returns:
        list[dict]: Ranked list of recommended movie dictionaries, each containing
            movie details and a 'similarity_score' between 0.0 and 1.0.
            Returns an empty list if the mood is invalid, top_n <= 0,
            or the dataset cannot be loaded.
    """
    # 1. Validate mood input safely
    if not isinstance(mood, str):
        return []

    normalized_mood = mood.strip().lower()
    if normalized_mood not in MOOD_QUERIES:
        return []

    # 2. Validate top_n safely (reject booleans because bool subclasses int in Python)
    if isinstance(top_n, bool) or not isinstance(top_n, int) or top_n <= 0:
        return []

    # 3. Load data and TF-IDF model safely
    try:
        movies_df, vectorizer, tfidf_matrix = _prepare_model(csv_path)
    except (FileNotFoundError, ValueError, pd.errors.EmptyDataError):
        return []

    # 4. Vectorize the mood query using the SAME fitted TF-IDF vectorizer
    mood_query_text = MOOD_QUERIES[normalized_mood]
    mood_vector = vectorizer.transform([mood_query_text])

    # 5. Compute cosine similarity between the mood query and every movie
    similarity_scores = cosine_similarity(mood_vector, tfidf_matrix).flatten()

    # 6. Rank movie indices from highest similarity score to lowest
    limit = min(top_n, len(movies_df))
    top_indices = similarity_scores.argsort()[::-1][:limit]

    # 7. Build a clean list of movie dictionaries, skipping zero-score matches
    recommendations: List[Dict[str, object]] = []
    for idx in top_indices:
        score = float(similarity_scores[idx])
        if score <= 0.0:
            continue

        row = movies_df.iloc[idx]
        rating_value = None if pd.isna(row["rating"]) else row["rating"]
        poster_value = "" if pd.isna(row["poster_file"]) else str(row["poster_file"])

        recommendations.append(
            {
                "movie_id": _safe_int(row["movie_id"]),
                "title": str(row["title"]),
                "genres": str(row["genres"]),
                "overview": str(row["overview"]),
                "mood_tags": str(row["mood_tags"]),
                "primary_mood": str(row["primary_mood"]),
                "release_year": _safe_int(row["release_year"]),
                "rating": rating_value,
                "poster_file": poster_value,
                "similarity_score": round(score, 4),
            }
        )

    return recommendations
