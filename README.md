# 🎬 MoodFlix AI

**An AI-powered, emotion-based movie recommendation system built with Python and Streamlit.**

MoodFlix AI detects emotions from facial expressions, webcam captures, and text input, then recommends movies based on the detected mood.

## ✨ Features

- **Facial Emotion Detection:** Detects seven facial expressions using DeepFace.
- **Webcam Emotion Detection:** Captures facial expressions directly through the webcam.
- **Text Emotion Detection:** Analyzes written text using NRCLex and VADER sentiment analysis.
- **Personalized Movie Recommendations:** Uses TF-IDF vectorization and cosine similarity to recommend relevant movies.
- **Movie Posters:** Displays movie posters alongside recommendations.
- **Interactive Interface:** Dark cinematic user interface built with Streamlit.
- **Privacy-conscious Processing:** Photos are processed in memory and are not intentionally saved permanently by the application.

## 🧠 Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| User Interface | Streamlit |
| Facial Emotion Detection | DeepFace, OpenCV, ONNX Runtime |
| Text Emotion Detection | NRCLex, VADER |
| Recommendation Engine | Pandas, Scikit-learn |
| Data Processing | NumPy |
| Image Processing | Pillow |
| Movie Data | TMDB API |

## 🏗️ Project Architecture

```mermaid
flowchart TD
    A[User Input] --> B[Streamlit Application]
    B --> C[Facial Emotion Detection]
    B --> D[Text Emotion Detection]
    C --> E[Detected Mood]
    D --> E
    E --> F[Movie Recommendation Engine]
    G[Movie Dataset] --> F
    F --> H[Recommended Movies]
    I[Movie Posters] --> H
    H --> B
```

## 📁 Project Structure

```text
MoodFlix-AI/
├── app.py
├── emotion_detection/
│   └── detector.py
├── recommendation/
│   └── recommender.py
├── data/
│   └── movies.csv
├── assets/
│   └── movie_posters/
├── .streamlit/
│   └── config.toml
├── fetch_posters.py
├── requirements.txt
├── .gitignore
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/sumaiyashaikh3010-maker/MoodFlix-AI.git
cd MoodFlix-AI
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment

**Windows:**

```powershell
.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the application

```bash
python -m streamlit run app.py
```

The application will open in your browser.

## 🎭 Supported Emotions

- Happy
- Sad
- Angry
- Fear
- Surprise
- Disgust
- Neutral

## 🎞️ Movie Recommendation System

The recommendation engine uses TF-IDF vectorization and cosine similarity to compare movie descriptions and mood-related information.

It generates a personalized list of five movie recommendations based on the detected emotion.

## 🔒 Privacy Notice

- Facial images are processed by the application server in memory.
- The application does not intentionally save uploaded or captured photos permanently.
- On public hosting, images are transmitted to the hosting server for processing.
- No external AI inference service is intentionally used for facial emotion detection.

## 🎯 Project Purpose

MoodFlix AI was developed as a practical learning project to explore:

- Artificial Intelligence and Machine Learning concepts.
- Facial expression and text-based emotion detection.
- Natural Language Processing.
- Content-based recommendation systems.
- Python application development.

## 👩‍💻 Author

**Sumaiya Shaikh**

GitHub: [@sumaiyashaikh3010-maker](https://github.com/sumaiyashaikh3010-maker)

---

*Built with Python, AI, and a love for movies. 🍿*
