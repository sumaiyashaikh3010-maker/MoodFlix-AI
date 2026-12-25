"""
Emotion detection module for MoodFlix AI.

This file currently implements text-based emotion detection using:
- NRCLex 4.1.0 (with load_token_list() — no extra NLTK/TextBlob downloads needed)
- VADER 3.3.2 (rule-based sentiment analysis for tone, negation, and emojis)

All detected moods are standardized to match DeepFace's 7 labels:
    happy, sad, angry, fear, surprise, disgust, neutral
"""

import logging
import os
import re
from typing import Dict, List

from nrclex import NRCLex
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

logger = logging.getLogger(__name__)

# Safety limits for facial image processing (no extra packages needed).
MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 10 MB
MAX_IMAGE_DIMENSION = 1280  # Maximum width or height (px) before resizing

# Map the 8 specific NRCLex emotions to our standardized MoodFlix labels.
# Note: NRCLex also outputs "positive" and "negative", which are general
# sentiment labels rather than specific emotions, so we leave those to VADER.
NRC_TO_MOOD: Dict[str, str] = {
    "joy": "happy",
    "trust": "happy",
    "anticipation": "happy",
    "sadness": "sad",
    "anger": "angry",
    "fear": "fear",
    "surprise": "surprise",
    "disgust": "disgust",
}

# Direct cue words used ONLY when two or more NRCLex emotions tie for the
# highest score. Exact token matching is used (no substring matching).
EMOTION_TIEBREAK_KEYWORDS: Dict[str, set] = {
    "joy": {"happy", "happiness", "joy", "excited", "glad", "delighted", "cheerful"},
    "sadness": {"sad", "sadness", "lonely", "heartbroken", "depressed", "crying", "grief"},
    "anger": {"angry", "anger", "furious", "rage", "mad", "livid", "hate", "annoyed"},
    "fear": {"afraid", "scared", "fear", "terrified", "anxious", "panic", "worried"},
    "surprise": {"surprised", "surprise", "amazed", "shocked", "astonished", "wow"},
    "disgust": {"disgust", "disgusting", "disgusted", "gross", "revolting", "nasty", "yuck", "repulsive"},
}

# Used to detect when VADER strongly disagrees with NRCLex (e.g., "not happy").
POSITIVE_MOODS = {"happy"}
NEGATIVE_MOODS = {"sad", "angry", "fear", "disgust"}

# VADER compound score thresholds (standard VADER guideline is +/- 0.05).
VADER_POS_THRESHOLD = 0.05
VADER_NEG_THRESHOLD = -0.05

# Stronger threshold for overriding an NRCLex emotion when negation is likely.
VADER_OVERRIDE_THRESHOLD = 0.25

# Create reusable analyzer instances once so repeated calls stay fast.
_nrc_analyzer = NRCLex()
_vader_analyzer = SentimentIntensityAnalyzer()


def _tokenize_text(text: str) -> List[str]:
    """
    Convert raw text into a list of lowercase alphabetic words.

    Using our own simple tokenizer lets us call NRCLex.load_token_list()
    directly without needing external TextBlob or NLTK corpus downloads.
    """
    return re.findall(r"[a-zA-Z]+", text.lower())


def _empty_result(source: str) -> Dict[str, object]:
    """Return a safe default dictionary when input is empty or invalid."""
    return {
        "mood": "neutral",
        "emotion_scores": {emotion: 0.0 for emotion in NRC_TO_MOOD},
        "vader_scores": {"neg": 0.0, "neu": 1.0, "pos": 0.0, "compound": 0.0},
        "source": source,
    }


def _resolve_top_emotion(
    emotion_scores: Dict[str, float],
    tokens: List[str],
    max_score: float,
) -> str:
    """
    Pick the winning NRCLex emotion.

    If only one emotion has the highest score, return it directly.
    If multiple emotions are tied, count exact token matches against
    emotion-specific cue words to break the tie fairly.
    """
    tied_emotions = [
        emotion for emotion, score in emotion_scores.items() if score == max_score
    ]

    # Clear winner — no tie-breaking needed
    if len(tied_emotions) == 1:
        return tied_emotions[0]

    # Count exact cue-word matches only among the tied emotions
    cue_counts = {
        emotion: sum(
            1 for token in tokens if token in EMOTION_TIEBREAK_KEYWORDS.get(emotion, set())
        )
        for emotion in tied_emotions
    }

    best_cue_count = max(cue_counts.values())
    if best_cue_count > 0:
        return max(tied_emotions, key=lambda emotion: cue_counts[emotion])

    # No cue words matched — keep the default first tied emotion
    return tied_emotions[0]


def detect_text_emotion(text: str) -> Dict[str, object]:
    """
    Detect a standardized mood from user-entered text.

    Args:
        text (str): Free-form text describing how the user feels.

    Returns:
        dict: A dictionary containing:
            - "mood": One of happy, sad, angry, fear, surprise, disgust, neutral
            - "emotion_scores": Dict of the 8 NRCLex emotion scores (0.0 to 1.0)
            - "vader_scores": Dict with VADER neg, neu, pos, and compound scores
            - "source": Which signal decided the mood (e.g. "nrclex+vader",
              "vader_override", "vader_fallback", "neutral", "empty_input",
              or "invalid_input")
    """
    # 1. Validate input safely
    if not isinstance(text, str):
        return _empty_result(source="invalid_input")

    cleaned_text = text.strip()
    if not cleaned_text:
        return _empty_result(source="empty_input")

    # 2. Run VADER on the original text (keeps punctuation, CAPS, and emojis)
    vader_scores = _vader_analyzer.polarity_scores(cleaned_text)
    compound = float(vader_scores["compound"])

    # 3. Tokenize text and run NRCLex 4.1.0 with load_token_list()
    tokens = _tokenize_text(cleaned_text)
    _nrc_analyzer.load_token_list(tokens)

    # Extract only the 8 specific emotion frequencies
    emotion_scores = {
        emotion: round(float(_nrc_analyzer.affect_frequencies.get(emotion, 0.0)), 4)
        for emotion in NRC_TO_MOOD
    }

    # Find the strongest NRCLex emotion, if any matched
    max_emotion_score = max(emotion_scores.values())
    if max_emotion_score > 0.0:
        # Use cue-word tie-breaking only if multiple emotions share the top score
        top_emotion = _resolve_top_emotion(emotion_scores, tokens, max_emotion_score)
        nrc_mood = NRC_TO_MOOD[top_emotion]

        # 4. Check for strong disagreement (e.g., "I am not happy today")
        if nrc_mood in POSITIVE_MOODS and compound <= -VADER_OVERRIDE_THRESHOLD:
            mood = "sad"
            source = "vader_override"
        elif nrc_mood in NEGATIVE_MOODS and compound >= VADER_OVERRIDE_THRESHOLD:
            mood = "happy"
            source = "vader_override"
        else:
            mood = nrc_mood
            source = "nrclex+vader"
    else:
        # 5. No emotion words found by NRCLex -> fall back to VADER sentiment
        if compound >= VADER_POS_THRESHOLD:
            mood = "happy"
            source = "vader_fallback"
        elif compound <= VADER_NEG_THRESHOLD:
            mood = "sad"
            source = "vader_fallback"
        else:
            mood = "neutral"
            source = "neutral"

    return {
        "mood": mood,
        "emotion_scores": emotion_scores,
        "vader_scores": vader_scores,
        "source": source,
    }


def _facial_error_result(error_message: str, source: str = "deepface_error") -> Dict[str, object]:
    """Return a safe error dictionary when facial emotion analysis cannot complete."""
    return {
        "mood": None,
        "confidence": 0.0,
        "emotion_scores": {},
        "source": source,
        "error": error_message,
    }


def detect_facial_emotion(image_bytes: bytes) -> Dict[str, object]:
    """
    Detect a standardized facial emotion from uploaded image bytes using DeepFace.

    Explicitly configures DeepFace's ONNX Runtime backend (when supported by
    the installed version) and enforces size limits to keep memory usage safe.

    Args:
        image_bytes (bytes): Raw bytes of an uploaded JPG, JPEG, or PNG image.

    Returns:
        dict: A dictionary containing:
            - "mood": Standardized emotion label (or None on failure)
            - "confidence": Dominant emotion confidence percentage (0.0 to 100.0)
            - "emotion_scores": Dict of all 7 DeepFace emotion scores (%)
            - "source": Detection source string
            - "error": Friendly error message string, or None on success
    """
    if not isinstance(image_bytes, (bytes, bytearray)) or len(image_bytes) == 0:
        return _facial_error_result(
            "The uploaded file is empty. Please upload a valid JPG, JPEG, or PNG image.",
            source="invalid_image",
        )

    if len(image_bytes) > MAX_IMAGE_BYTES:
        max_mb = MAX_IMAGE_BYTES // (1024 * 1024)
        return _facial_error_result(
            f"This image is too large. Please use a photo smaller than {max_mb} MB.",
            source="image_too_large",
        )

    # Explicitly select DeepFace's ONNX backend before importing DeepFace.
    # Confirmed supported via DEEPFACE_BACKEND_ENGINE in deepface 0.0.106.
    os.environ.setdefault("DEEPFACE_BACKEND_ENGINE", "onnx")

    # Lazy imports keep text-only usage fast and lightweight.
    try:
        import cv2
        import numpy as np
        from deepface import DeepFace
    except Exception as exc:
        logger.error("Failed to import facial emotion dependencies: %s: %s", type(exc).__name__, exc)
        return _facial_error_result(
            "Facial emotion detection is currently unavailable. Please check your setup and try again.",
            source="import_error",
        )

    # Decode image bytes into an OpenCV BGR array and resize if excessively large.
    try:
        buffer = np.frombuffer(image_bytes, dtype=np.uint8)
        image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
        if image is None:
            return _facial_error_result(
                "Could not read the image. Please make sure it is a valid JPG, JPEG, or PNG file.",
                source="invalid_image",
            )

        height, width = image.shape[:2]
        longest_side = max(height, width)
        if longest_side > MAX_IMAGE_DIMENSION:
            scale = MAX_IMAGE_DIMENSION / float(longest_side)
            new_width = max(1, int(round(width * scale)))
            new_height = max(1, int(round(height * scale)))
            image = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)
    except Exception as exc:
        logger.error("Failed to decode or resize image: %s: %s", type(exc).__name__, exc)
        return _facial_error_result(
            "We could not process this image. Please try another JPG, JPEG, or PNG photo.",
            source="invalid_image",
        )

    # Run DeepFace emotion analysis (matching test_deepface.py configuration).
    try:
        results = DeepFace.analyze(
            img_path=image,
            actions=["emotion"],
            detector_backend="opencv",
            enforce_detection=True,
            silent=True,
        )

        if isinstance(results, dict):
            results = [results]

        if not results:
            return _facial_error_result(
                "No face could be detected in the image. "
                "Please try a clearer, well-lit, front-facing photo.",
                source="no_face_detected",
            )

        face = results[0]
        raw_scores = face.get("emotion", {})
        emotion_scores = {
            str(label).strip().lower(): round(float(score), 2)
            for label, score in raw_scores.items()
        }

        dominant_mood = str(face.get("dominant_emotion", "neutral")).strip().lower()
        confidence = round(float(emotion_scores.get(dominant_mood, 0.0)), 2)

        return {
            "mood": dominant_mood,
            "confidence": confidence,
            "emotion_scores": emotion_scores,
            "source": "deepface_onnx",
            "error": None,
        }
    except ValueError:
        return _facial_error_result(
            "No face could be detected in the image. "
            "Please try a clearer, well-lit, front-facing photo.",
            source="no_face_detected",
        )
    except Exception as exc:
        # Log technical details for developers without logging any image data.
        logger.error("Facial emotion analysis failed: %s: %s", type(exc).__name__, exc)
        return _facial_error_result(
            "We couldn't analyze this photo right now. Please try another clear, front-facing JPG, JPEG, or PNG image.",
            source="deepface_error",
        )
