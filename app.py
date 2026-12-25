"""
MoodFlix AI — Streamlit Web Application (Initial UI Layout)

This file creates the visual foundation of MoodFlix AI:
- Dark cinematic styling
- Welcome header and overview
- Two separated input mode options (Facial & Text Emotion Detection)
- Placeholder section for movie recommendations

Note: Emotion detection and recommendation logic will be connected in
the next step.
"""

import html
from pathlib import Path
from typing import Optional

import streamlit as st

from emotion_detection.detector import (
    MAX_IMAGE_BYTES,
    detect_facial_emotion,
    detect_text_emotion,
)
from recommendation.recommender import recommend_movies

POSTERS_DIR = Path(__file__).resolve().parent / "assets" / "movie_posters"
MAX_IMAGE_MB = MAX_IMAGE_BYTES // (1024 * 1024)


def get_local_poster_path(poster_file: object) -> Optional[Path]:
    """Return the validated local poster Path if it exists, otherwise None."""
    if not poster_file:
        return None
    filename = Path(str(poster_file).strip()).name
    if not filename:
        return None
    candidate = POSTERS_DIR / filename
    return candidate if candidate.is_file() else None

# Emoji icons for displaying each standardized mood clearly
MOOD_EMOJIS = {
    "happy": "😊",
    "sad": "😢",
    "angry": "😠",
    "fear": "😨",
    "surprise": "😮",
    "disgust": "🤢",
    "neutral": "😐",
}

# ---------------------------------------------------------------------------
# 1. Page Configuration
# Must be the first Streamlit command in the script.
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="MoodFlix AI",
    page_icon="🎬",
    layout="wide",
)

# ---------------------------------------------------------------------------
# 2. Dark Cinematic Theme Styling
# Applied through st.markdown() so only app.py needs to be modified.
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
        /* Main app background */
        .stApp {
            background: linear-gradient(160deg, #0b0d17 0%, #14182b 55%, #090b12 100%);
            color: #f5f5f7;
        }

        /* Subtle dark top header */
        header[data-testid="stHeader"] {
            background: rgba(11, 13, 23, 0.75);
        }

        /* Main hero title & subtitle */
        .hero-title {
            font-size: 3rem;
            font-weight: 800;
            letter-spacing: 0.02em;
            color: #ffffff;
            margin-bottom: 0.25rem;
        }

        .hero-accent {
            color: #e50914;
        }

        .hero-subtitle {
            font-size: 1.25rem;
            color: #c5cad8;
            margin-bottom: 1.5rem;
        }

        /* Reusable dark cinematic card */
        .cinema-card {
            background: rgba(255, 255, 255, 0.04);
            border: 1px solid rgba(255, 255, 255, 0.10);
            border-radius: 14px;
            padding: 1.4rem 1.6rem;
            margin-bottom: 1rem;
        }

        .card-title {
            font-size: 1.2rem;
            font-weight: 700;
            color: #ffffff;
            margin-bottom: 0.5rem;
        }

        .card-text {
            font-size: 0.98rem;
            color: #b8bfd0;
            line-height: 1.55;
        }

        .section-heading {
            font-size: 1.5rem;
            font-weight: 700;
            color: #ffffff;
            margin-top: 1.5rem;
            margin-bottom: 0.75rem;
        }

        /* Movie recommendation cards */
        .movie-card {
            background: rgba(255, 255, 255, 0.045);
            border: 1px solid rgba(255, 255, 255, 0.11);
            border-radius: 14px;
            padding: 1.25rem 1.5rem;
            box-shadow: 0 8px 24px rgba(0, 0, 0, 0.30);
            transition: border-color 0.2s ease, background 0.2s ease;
        }

        .movie-card:hover {
            border-color: rgba(229, 9, 20, 0.50);
            background: rgba(255, 255, 255, 0.065);
        }

        .movie-header {
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            gap: 0.6rem;
            margin-bottom: 0.75rem;
        }

        .movie-title {
            font-size: 1.25rem;
            font-weight: 700;
            color: #ffffff;
            line-height: 1.3;
        }

        .movie-rank {
            color: #e50914;
            margin-right: 0.35rem;
        }

        .match-badge {
            display: inline-block;
            background: rgba(229, 9, 20, 0.18);
            border: 1px solid rgba(229, 9, 20, 0.55);
            color: #ff6b72;
            font-size: 0.85rem;
            font-weight: 700;
            padding: 0.25rem 0.65rem;
            border-radius: 999px;
            white-space: nowrap;
        }

        .meta-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
            margin-bottom: 0.85rem;
        }

        .meta-chip {
            display: inline-block;
            background: rgba(255, 255, 255, 0.08);
            border: 1px solid rgba(255, 255, 255, 0.14);
            color: #e4e7f0;
            font-size: 0.82rem;
            font-weight: 600;
            padding: 0.2rem 0.6rem;
            border-radius: 999px;
        }

        .genre-chip {
            display: inline-block;
            background: rgba(99, 125, 255, 0.14);
            border: 1px solid rgba(130, 152, 255, 0.32);
            color: #c7d2fe;
            font-size: 0.8rem;
            padding: 0.2rem 0.6rem;
            border-radius: 999px;
        }

        .movie-overview {
            font-size: 0.95rem;
            color: #c4cad8;
            line-height: 1.55;
            display: -webkit-box;
            -webkit-line-clamp: 4;
            -webkit-box-orient: vertical;
            overflow: hidden;
            margin: 0;
        }

        /* Keep images crisp and rounded without stretching */
        div[data-testid="stImage"] img {
            width: 100%;
            height: auto;
            border-radius: 12px;
            border: 1px solid rgba(255, 255, 255, 0.12);
            box-shadow: 0 8px 24px rgba(0, 0, 0, 0.45);
        }

        .poster-placeholder {
            width: 100%;
            max-width: 190px;
            aspect-ratio: 2 / 3;
            background: rgba(255, 255, 255, 0.04);
            border: 1px dashed rgba(255, 255, 255, 0.18);
            border-radius: 12px;
            display: flex;
            flex-direction: column;
            justify-content: center;
            align-items: center;
            text-align: center;
            padding: 1rem;
        }

        /* Responsive adjustments for smaller screens */
        @media (max-width: 768px) {
            .movie-card {
                padding: 1rem 1.1rem;
            }
            .movie-title {
                font-size: 1.1rem;
            }
            .poster-placeholder {
                max-width: 150px;
            }
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# 3. Main Heading & Subtitle
# ---------------------------------------------------------------------------
st.markdown(
    '<h1 class="hero-title">MoodFlix <span class="hero-accent">AI</span></h1>',
    unsafe_allow_html=True,
)
st.markdown(
    '<p class="hero-subtitle">Discover movies that match your mood.</p>',
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# 4. Welcome Section
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="cinema-card">
        <div class="card-title">Welcome to MoodFlix AI 🍿</div>
        <div class="card-text">
            MoodFlix AI uses artificial intelligence to understand how you feel
            and recommend films tailored to your current emotion. Choose how you
            would like to share your mood below—via a photo/webcam or a short
            text message—and get personalized movie picks.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# 5. Emotion Detection Mode Selection (UI Only — No Backend Logic Yet)
# ---------------------------------------------------------------------------
st.markdown(
    '<h2 class="section-heading">Choose How to Detect Your Mood</h2>',
    unsafe_allow_html=True,
)

col_face, col_text = st.columns(2, gap="large")

with col_face:
    st.markdown(
        """
        <div class="cinema-card">
            <div class="card-title">📸 Facial Emotion Detection</div>
            <div class="card-text">
                Upload a photo or use your webcam so MoodFlix AI can analyze
                your facial expression and identify your mood.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.success("Ready to use! Upload a photo or use your webcam below.")

with col_text:
    st.markdown(
        """
        <div class="cinema-card">
            <div class="card-title">💬 Text Emotion Detection</div>
            <div class="card-text">
                Type a sentence describing how you feel and let MoodFlix AI
                detect the emotion behind your words.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.success("Ready to use! Select Text Emotion Detection below.")

# Mode selector
selected_mode = st.radio(
    "Select an input method:",
    options=["Facial Emotion Detection", "Text Emotion Detection"],
    horizontal=True,
)
st.caption(f"Currently selected mode: **{selected_mode}**")

# Track recommendations for the current run (only populated after mood detection)
active_mood = None
recommended_movies = None

# ---------------------------------------------------------------------------
# 5b. Active Mode Interface
# ---------------------------------------------------------------------------
if selected_mode == "Text Emotion Detection":
    st.markdown(
        '<h3 class="section-heading">💬 Describe How You Feel</h3>',
        unsafe_allow_html=True,
    )

    user_text = st.text_area(
        "Tell MoodFlix AI about your mood:",
        placeholder="Example: I am feeling really happy and excited today!",
        height=120,
    )

    if st.button("Detect My Mood", type="primary"):
        if not user_text.strip():
            st.warning("Please enter a sentence describing how you feel.")
        else:
            result = detect_text_emotion(user_text)

            detected_mood = str(result.get("mood", "neutral"))
            source = str(result.get("source", "unknown"))
            emotion_scores = result.get("emotion_scores", {})
            vader_scores = result.get("vader_scores", {})
            compound = vader_scores.get("compound") if isinstance(vader_scores, dict) else None

            emoji = MOOD_EMOJIS.get(detected_mood, "🎭")

            # Display main mood result card
            st.markdown(
                f"""
                <div class="cinema-card">
                    <div class="card-title">Detected Mood: {emoji} {detected_mood.title()}</div>
                    <div class="card-text">
                        Detection source: <code>{source}</code>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Display VADER compound score and NRCLex emotion scores
            metric_col, scores_col = st.columns([1, 2], gap="large")

            with metric_col:
                if compound is not None:
                    st.metric(
                        label="VADER Compound Score",
                        value=f"{float(compound):.4f}",
                        help="Ranges from -1.0 (very negative) to +1.0 (very positive).",
                    )
                else:
                    st.info("VADER compound score is not available.")

            with scores_col:
                if isinstance(emotion_scores, dict) and emotion_scores:
                    st.markdown("**NRCLex Emotion Scores**")
                    sorted_scores = sorted(
                        emotion_scores.items(),
                        key=lambda item: float(item[1]),
                        reverse=True,
                    )
                    for emotion_name, score in sorted_scores:
                        score_value = float(score)
                        clamped_value = max(0.0, min(1.0, score_value))
                        st.progress(
                            clamped_value,
                            text=f"{emotion_name.title()}: {score_value:.4f}",
                        )
                else:
                    st.info("Emotion scores are not available.")

            # Automatically fetch top 5 movie recommendations for the detected mood
            active_mood = detected_mood
            recommended_movies = recommend_movies(detected_mood, top_n=5)

else:
    st.markdown(
        '<h3 class="section-heading">📸 Facial Emotion Detection</h3>',
        unsafe_allow_html=True,
    )

    st.info(
        "**Privacy Notice:** On local installations, your photos are processed by your "
        "**local** server. On public hosting, photos are transmitted to the **hosting server** "
        "for analysis. MoodFlix AI does **not** intentionally save photos permanently or "
        "send them to external AI services. Maximum image size: "
        f"**{MAX_IMAGE_MB} MB**."
    )

    def _run_and_display_facial_analysis(
        image_bytes: bytes,
    ):
        """Run facial emotion detection in memory and render results safely."""
        with st.spinner("Analyzing facial expression..."):
            result = detect_facial_emotion(image_bytes)

        error_msg = result.get("error")
        if error_msg:
            st.warning(str(error_msg))
            return None, None

        detected_mood = str(result.get("mood", "neutral"))
        confidence = float(result.get("confidence", 0.0))
        source = str(result.get("source", "deepface_onnx"))
        emotion_scores = result.get("emotion_scores", {})
        emoji = MOOD_EMOJIS.get(detected_mood, "🎭")

        st.markdown(
            f"""
            <div class="cinema-card">
                <div class="card-title">
                    Detected Mood: {emoji} {detected_mood.title()}
                </div>
                <div class="card-text">
                    Confidence: <strong>{confidence:.1f}%</strong>
                    &nbsp;|&nbsp; Source: <code>{source}</code>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.metric(
            label="Dominant Emotion Confidence",
            value=f"{confidence:.1f}%",
        )

        if isinstance(emotion_scores, dict) and emotion_scores:
            st.markdown("**DeepFace Emotion Scores (%)**")
            sorted_scores = sorted(
                emotion_scores.items(),
                key=lambda item: float(item[1]),
                reverse=True,
            )
            for emotion_name, score in sorted_scores:
                score_value = float(score)
                clamped_value = max(0.0, min(1.0, score_value / 100.0))
                st.progress(
                    clamped_value,
                    text=f"{emotion_name.title()}: {score_value:.1f}%",
                )

        return detected_mood, recommend_movies(detected_mood, top_n=5)

    upload_tab, webcam_tab = st.tabs(["📁 Upload Photo", "📷 Webcam Capture"])

    with upload_tab:
        uploaded_file = st.file_uploader(
            f"Upload a clear, front-facing photo (JPG, JPEG, or PNG — max {MAX_IMAGE_MB} MB):",
            type=["jpg", "jpeg", "png"],
        )

        if uploaded_file is not None:
            image_bytes = uploaded_file.getvalue()
            if len(image_bytes) > MAX_IMAGE_BYTES:
                st.warning(
                    f"This image is too large ({len(image_bytes) / (1024 * 1024):.1f} MB). "
                    f"Please upload a photo smaller than {MAX_IMAGE_MB} MB."
                )
            else:
                preview_col, result_col = st.columns([1, 2], gap="large")

                with preview_col:
                    st.image(image_bytes, caption="Uploaded Photo", width="stretch")

                with result_col:
                    st.caption(
                        "Click the button below to analyze your facial expression and get "
                        "personalized movie recommendations."
                    )
                    if st.button("Detect Mood from Photo", type="primary"):
                        active_mood, recommended_movies = _run_and_display_facial_analysis(
                            image_bytes
                        )
        else:
            st.info(
                f"Upload a JPG, JPEG, or PNG photo (up to {MAX_IMAGE_MB} MB) above "
                "to detect your facial expression."
            )

    with webcam_tab:
        st.caption(
            "**Camera Permission Required:** When prompted by your browser, click **Allow** "
            "to enable your webcam. If your camera is missing or permission is denied, "
            "switch to the **Upload Photo** tab."
        )

        webcam_photo = st.camera_input("Capture a clear, front-facing photo using your webcam:")

        if webcam_photo is not None:
            webcam_bytes = webcam_photo.getvalue()
            if not webcam_bytes:
                st.warning(
                    "The captured webcam image is empty or invalid. Please try taking another photo."
                )
            elif len(webcam_bytes) > MAX_IMAGE_BYTES:
                st.warning(
                    f"The captured image exceeds the {MAX_IMAGE_MB} MB limit. "
                    "Please try capturing another photo."
                )
            else:
                cam_preview_col, cam_result_col = st.columns([1, 2], gap="large")

                with cam_preview_col:
                    st.image(
                        webcam_bytes,
                        caption="Captured Webcam Photo",
                        width="stretch",
                    )

                with cam_result_col:
                    st.caption(
                        "Click the button below to analyze your captured expression and get "
                        "personalized movie recommendations."
                    )
                    if st.button("Detect Mood from Webcam", type="primary"):
                        active_mood, recommended_movies = _run_and_display_facial_analysis(
                            webcam_bytes
                        )
        else:
            st.caption(
                "No photo captured yet. Allow camera access above and click **Take Photo**."
            )

st.divider()

# ---------------------------------------------------------------------------
# 6. Movie Recommendations Section
# ---------------------------------------------------------------------------
st.markdown(
    '<h2 class="section-heading">🎥 Recommended Movies</h2>',
    unsafe_allow_html=True,
)

if recommended_movies is None:
    st.markdown(
        """
        <div class="cinema-card">
            <div class="card-title">Your personalized watchlist will appear here</div>
            <div class="card-text">
                Choose <strong>Facial Emotion Detection</strong> or
                <strong>Text Emotion Detection</strong> above to detect your mood
                and see your top 5 movie picks.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
elif not recommended_movies:
    st.info(
        f"No matching movie recommendations were found for the mood "
        f"'{active_mood}'. Please try describing your mood in a different way."
    )
else:
    mood_emoji = MOOD_EMOJIS.get(str(active_mood), "🎭")
    st.caption(
        f"Showing top **{len(recommended_movies)}** recommendations for mood: "
        f"**{mood_emoji} {str(active_mood).title()}**"
    )

    for rank, movie in enumerate(recommended_movies, start=1):
        title = html.escape(str(movie.get("title", "Untitled")))
        release_year = movie.get("release_year")
        year_display = html.escape(str(release_year)) if release_year is not None else "N/A"

        raw_rating = movie.get("rating")
        if raw_rating is None or str(raw_rating).strip() == "":
            rating_display = "Not rated"
        else:
            try:
                rating_display = f"{float(raw_rating):.1f} / 10"
            except (TypeError, ValueError):
                rating_display = html.escape(str(raw_rating))

        genres_raw = str(movie.get("genres", "")).strip()
        genre_list = [g for g in genres_raw.split() if g]
        if genre_list:
            genre_chips_html = "".join(
                f'<span class="genre-chip">{html.escape(genre)}</span>'
                for genre in genre_list
            )
        else:
            genre_chips_html = '<span class="genre-chip">N/A</span>'

        overview = html.escape(str(movie.get("overview", "No description available.")))
        similarity_pct = float(movie.get("similarity_score", 0.0)) * 100
        poster_path = get_local_poster_path(movie.get("poster_file", ""))

        poster_col, info_col = st.columns([1, 4], gap="medium")

        with poster_col:
            if poster_path is not None:
                st.image(str(poster_path), width="stretch")
            else:
                st.markdown(
                    """
                    <div class="poster-placeholder">
                        <div style="font-size:2rem; margin-bottom:0.4rem;">🎬</div>
                        <div class="card-text" style="font-size:0.85rem;">Poster Unavailable</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        with info_col:
            st.markdown(
                f"""
                <div class="movie-card">
                    <div class="movie-header">
                        <div class="movie-title">
                            <span class="movie-rank">#{rank}</span>{title}
                        </div>
                        <span class="match-badge">Match: {similarity_pct:.1f}%</span>
                    </div>
                    <div class="meta-row">
                        <span class="meta-chip">📅 {year_display}</span>
                        <span class="meta-chip">⭐ {rating_display}</span>
                        {genre_chips_html}
                    </div>
                    <p class="movie-overview">{overview}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown('<div style="height: 0.75rem;"></div>', unsafe_allow_html=True)
