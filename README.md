# MoodFlix AI

An emotion-based movie recommendation system built with Python. MoodFlix AI detects a user's current mood and recommends movies that match (or complement) that emotion.

## Project Objectives

- Learn and apply core AI/ML concepts step by step in a real project.
- Build a modular **emotion detection** component that classifies user mood.
- Build a **recommendation engine** that maps emotions to suitable movies.
- Create a clean, interactive Python application (`app.py`) to tie everything together.
- Develop, test, and understand each component independently before connecting them.

## Planned Architecture

The project separates concerns into distinct modules so each part is easy to learn, build, and test on its own:

```mermaid
flowchart LR
    User["User Input (Text / Image / Webcam)"] --> App["app.py (User Interface)"]
    App --> Detector["emotion_detection/detector.py"]
    Detector --> Mood["Detected Emotion"]
    Mood --> Recommender["recommendation/recommender.py"]
    Data["data/ (Movie Dataset)"] --> Recommender
    Recommender --> Results["Recommended Movies + Posters"]
    Posters["assets/movie_posters/"] --> Results
    Results --> App
```

## Project Structure

```text
MoodFlix-AI/
├── app.py                        # Main entry point & user interface (to be implemented)
├── emotion_detection/
│   └── detector.py               # Emotion detection logic (to be implemented)
├── recommendation/
│   └── recommender.py            # Movie recommendation logic (to be implemented)
├── data/                         # Datasets (CSV/JSON) — added later
├── assets/
│   └── movie_posters/            # Local movie poster images — added later
├── requirements.txt              # Planned Python package dependencies
├── .gitignore                    # Files/folders ignored by Git
└── README.md                     # Project overview and architecture
```

## Planned Development Steps

1. **Project Setup** *(Current step)* — Clean folder structure, empty modules, and documentation.
2. **Environment Setup** — Create a virtual environment and install only the packages needed for the first component.
3. **Movie Dataset** — Select and inspect a movie dataset inside `data/`.
4. **Recommendation Engine** — Implement and test `recommendation/recommender.py` independently.
5. **Emotion Detection** — Choose input type (text, image/webcam, or both), then implement and test `emotion_detection/detector.py`.
6. **Application Interface** — Connect both modules inside `app.py` and display recommendations with posters.

## Status

Initial scaffold complete. No packages, datasets, or pretrained models have been installed or downloaded yet.
