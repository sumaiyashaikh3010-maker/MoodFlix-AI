"""
One-time script to fetch movie posters from TMDB for MoodFlix AI.

Authentication:
    Uses a TMDB v3 API Key read from the TMDB_API_KEY environment variable.
    Never hardcode your API key inside this file.

Usage (PowerShell):
    $env:TMDB_API_KEY = "your_tmdb_v3_api_key"
    python fetch_posters.py

Safety features:
- Strict title + release-year matching to avoid wrong posters
- Validates downloaded bytes with HTTP status, Content-Type, and Pillow
- Creates a backup (data/movies.csv.bak) before updating data/movies.csv
- Atomic CSV write so a crash cannot corrupt your dataset
- Safe to re-run: skips movies whose local poster is already saved
"""

import csv
from io import BytesIO
import os
from pathlib import Path
import re
import shutil
import sys
import time
from typing import Dict, List, Optional

from PIL import Image
import requests

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "data" / "movies.csv"
BACKUP_PATH = PROJECT_ROOT / "data" / "movies.csv.bak"
POSTERS_DIR = PROJECT_ROOT / "assets" / "movie_posters"

TMDB_SEARCH_URL = "https://api.themoviedb.org/3/search/movie"
TMDB_IMAGE_BASE_URL = "https://image.tmdb.org/t/p/w500"

REQUEST_TIMEOUT_SECONDS = 15
REQUEST_DELAY_SECONDS = 0.5
MAX_RETRIES = 3
BACKOFF_BASE_SECONDS = 1.0
TRANSIENT_STATUS_CODES = {429, 500, 502, 503, 504}
USER_AGENT = "MoodFlix-AI-PosterFetcher/1.0"


def normalize_title(title: str) -> str:
    """
    Normalize a movie title for strict comparison.

    Converts to lowercase, removes punctuation, and collapses whitespace
    so minor formatting differences (e.g., ':' vs space) do not block an
    exact title match.
    """
    cleaned = re.sub(r"[^a-z0-9\s]", "", title.lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def find_strict_match(
    results: List[Dict[str, object]],
    expected_title: str,
    expected_year: str,
) -> Optional[Dict[str, object]]:
    """
    Return the TMDB result matching BOTH exact normalized title and release year,
    with a non-empty poster_path. Returns None if no strict match exists.
    """
    target_title = normalize_title(expected_title)
    target_year = expected_year.strip()

    for item in results:
        poster_path = str(item.get("poster_path") or "").strip()
        if not poster_path:
            continue

        release_date = str(item.get("release_date") or "").strip()
        if not target_year or not release_date.startswith(f"{target_year}-"):
            continue

        tmdb_title = normalize_title(str(item.get("title") or ""))
        tmdb_original_title = normalize_title(str(item.get("original_title") or ""))

        if target_title in (tmdb_title, tmdb_original_title):
            return item

    return None


def get_with_retries(
    session: requests.Session,
    url: str,
    stage: str,
    params: Optional[Dict[str, str]] = None,
) -> requests.Response:
    """
    Perform a GET request using a persistent session with limited retries
    and exponential backoff for temporary connection/server errors.

    Never logs query parameters or API keys.
    """
    last_error: Optional[Exception] = None

    for attempt in range(1, MAX_RETRIES + 2):  # 1 initial try + up to MAX_RETRIES retries
        try:
            response = session.get(
                url,
                params=params,
                timeout=REQUEST_TIMEOUT_SECONDS,
            )

            if response.status_code == 401:
                raise RuntimeError(
                    "TMDB rejected your API key (HTTP 401). "
                    "Please check your TMDB_API_KEY v3 value."
                )

            if response.status_code in TRANSIENT_STATUS_CODES and attempt <= MAX_RETRIES:
                if response.status_code == 429:
                    retry_after = response.headers.get("Retry-After", "")
                    try:
                        wait_seconds = max(1.0, float(retry_after))
                    except ValueError:
                        wait_seconds = BACKOFF_BASE_SECONDS * (2 ** (attempt - 1))
                else:
                    wait_seconds = BACKOFF_BASE_SECONDS * (2 ** (attempt - 1))

                print(
                    f"    [RETRY {attempt}/{MAX_RETRIES}] Temporary HTTP {response.status_code} "
                    f"during {stage}. Waiting {wait_seconds:.1f}s..."
                )
                time.sleep(wait_seconds)
                continue

            response.raise_for_status()
            return response

        except RuntimeError:
            raise
        except (requests.ConnectionError, requests.Timeout) as exc:
            last_error = exc
            if attempt <= MAX_RETRIES:
                wait_seconds = BACKOFF_BASE_SECONDS * (2 ** (attempt - 1))
                print(
                    f"    [RETRY {attempt}/{MAX_RETRIES}] {type(exc).__name__} "
                    f"during {stage}. Waiting {wait_seconds:.1f}s..."
                )
                time.sleep(wait_seconds)
                continue
            raise RuntimeError(
                f"{stage} failed after {MAX_RETRIES} retries ({type(exc).__name__}: {exc})"
            ) from exc
        except requests.HTTPError as exc:
            raise RuntimeError(
                f"{stage} failed with HTTP error ({exc})"
            ) from exc

    raise RuntimeError(f"{stage} failed after {MAX_RETRIES} retries: {last_error}")


def search_tmdb_movie(
    session: requests.Session,
    api_key: str,
    title: str,
    release_year: str,
) -> Optional[Dict[str, object]]:
    """
    Search TMDB v3 API by title and release year and return a strict match.

    Raises RuntimeError if TMDB rejects the API key (HTTP 401) or retries fail.
    """
    params = {
        "api_key": api_key,
        "query": title,
        "year": release_year,
        "include_adult": "false",
    }

    response = get_with_retries(
        session=session,
        url=TMDB_SEARCH_URL,
        stage="TMDB API search",
        params=params,
    )

    payload = response.json()
    results = payload.get("results", [])

    if not isinstance(results, list):
        return None

    return find_strict_match(results, expected_title=title, expected_year=release_year)


def is_valid_image_file(path: Path) -> bool:
    """Return True if path exists and Pillow verifies it as a valid image."""
    if not path.is_file():
        return False
    try:
        with Image.open(path) as img:
            img.verify()
        return True
    except Exception:
        return False


def download_and_validate_poster(
    session: requests.Session,
    poster_path: str,
    destination: Path,
) -> bool:
    """
    Download a w500 poster from TMDB, validate it with Content-Type and Pillow,
    convert it to a genuine RGB JPEG (handling transparency on a dark background),
    and save it atomically to destination.
    """
    image_url = f"{TMDB_IMAGE_BASE_URL}{poster_path}"
    response = get_with_retries(
        session=session,
        url=image_url,
        stage="poster image download",
    )

    content_type = response.headers.get("Content-Type", "").lower()
    if not content_type.startswith("image/"):
        print(f"    [ERROR] Invalid Content-Type '{content_type}' for {image_url}")
        return False

    image_bytes = response.content
    if not image_bytes:
        print("    [ERROR] Downloaded image is empty.")
        return False

    # First verify the bytes represent a valid, uncorrupted image file.
    try:
        with Image.open(BytesIO(image_bytes)) as img:
            img.verify()
    except Exception as exc:
        print(f"    [ERROR] Image validation failed: {exc}")
        return False

    # Re-open after verify() to convert PNG/WebP/other formats to genuine RGB JPEG.
    # Transparency is composited onto a dark cinematic background (#0b0d17).
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp_dest = destination.with_suffix(".tmp")
    try:
        with Image.open(BytesIO(image_bytes)) as img:
            if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
                rgba_img = img.convert("RGBA")
                background = Image.new("RGB", rgba_img.size, (11, 13, 23))
                background.paste(rgba_img, mask=rgba_img.getchannel("A"))
                rgb_img = background
            else:
                rgb_img = img.convert("RGB")

            rgb_img.save(temp_dest, format="JPEG", quality=90)
    except Exception as exc:
        if temp_dest.exists():
            temp_dest.unlink(missing_ok=True)
        print(f"    [ERROR] JPEG conversion failed: {exc}")
        return False

    temp_dest.replace(destination)
    return True


def write_csv_safely(
    csv_path: Path,
    backup_path: Path,
    fieldnames: List[str],
    rows: List[Dict[str, str]],
) -> bool:
    """
    Create a backup of movies.csv only if it does not already exist,
    then atomically write the updated CSV. Returns True if a new backup was created.
    """
    created_backup = False
    if not backup_path.exists():
        shutil.copy2(csv_path, backup_path)
        created_backup = True

    temp_csv = csv_path.with_suffix(".csv.tmp")
    with temp_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    temp_csv.replace(csv_path)
    return created_backup


def main() -> None:
    print("=== MoodFlix AI: TMDB Poster Fetcher ===\n")

    # 1. Read TMDB v3 API Key from environment variable
    api_key = os.environ.get("TMDB_API_KEY", "").strip()
    if not api_key:
        print("[ERROR] TMDB_API_KEY environment variable is not set.")
        print("Set it in your PowerShell session before running this script:")
        print('  $env:TMDB_API_KEY = "your_tmdb_v3_api_key"')
        print("  python fetch_posters.py")
        sys.exit(1)

    # 2. Verify data/movies.csv exists
    if not DATA_PATH.is_file():
        print(f"[ERROR] Movie dataset not found: {DATA_PATH}")
        sys.exit(1)

    # 3. Load CSV rows while preserving exact column order and UTF-8 text
    with DATA_PATH.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)

    if "poster_file" not in fieldnames or not rows:
        print("[ERROR] data/movies.csv is empty or missing the 'poster_file' column.")
        sys.exit(1)

    POSTERS_DIR.mkdir(parents=True, exist_ok=True)

    downloaded_count = 0
    skipped_count = 0
    not_found_count = 0
    failed_count = 0
    csv_changed = False

    print(f"Found {len(rows)} movies in data/movies.csv.\n")

    # 4. Process each movie one by one using a persistent HTTP session
    with requests.Session() as session:
        session.headers.update({"User-Agent": USER_AGENT})

        for row in rows:
            movie_id = str(row.get("movie_id", "")).strip()
            title = str(row.get("title", "")).strip()
            release_year = str(row.get("release_year", "")).strip()
            existing_poster = str(row.get("poster_file", "")).strip()

            if not movie_id or not title or not release_year:
                print(f"[SKIP] Missing id/title/year for row: {title or movie_id}")
                failed_count += 1
                continue

            filename = f"{movie_id}.jpg"
            dest_path = POSTERS_DIR / filename

            # Skip only if already linked in CSV AND the image file passes validation
            if existing_poster:
                existing_path = POSTERS_DIR / Path(existing_poster).name
                if existing_path.is_file():
                    if is_valid_image_file(existing_path):
                        print(f"[SKIP] #{movie_id} {title} ({release_year}) — valid poster already exists.")
                        skipped_count += 1
                        continue
                    print(f"[WARN] #{movie_id} {title} ({release_year}) — existing poster '{existing_path.name}' is corrupted; re-downloading...")

            # If the target image file already exists locally, validate and link it
            if dest_path.is_file():
                if is_valid_image_file(dest_path):
                    row["poster_file"] = filename
                    csv_changed = True
                    skipped_count += 1
                    print(f"[LINK] #{movie_id} {title} ({release_year}) — linked existing {filename}.")
                    continue
                print(f"[WARN] Existing file {filename} is invalid; re-downloading...")

            try:
                match = search_tmdb_movie(session, api_key, title=title, release_year=release_year)
                if match is None:
                    print(f"[MISS] #{movie_id} {title} ({release_year}) — no strict match found.")
                    not_found_count += 1
                    time.sleep(REQUEST_DELAY_SECONDS)
                    continue

                poster_path = str(match["poster_path"])
                ok = download_and_validate_poster(session, poster_path, dest_path)
                if ok:
                    row["poster_file"] = filename
                    csv_changed = True
                    downloaded_count += 1
                    print(f"[OK]   #{movie_id} {title} ({release_year}) -> {filename}")
                else:
                    failed_count += 1
            except RuntimeError as exc:
                error_text = str(exc)
                if "HTTP 401" in error_text:
                    # Stop immediately on invalid API key (HTTP 401)
                    print(f"\n[ERROR] {error_text}")
                    if csv_changed:
                        created_backup = write_csv_safely(DATA_PATH, BACKUP_PATH, fieldnames, rows)
                        backup_note = f"backup created at {BACKUP_PATH.name}" if created_backup else f"existing backup preserved at {BACKUP_PATH.name}"
                        print(f"Saved partial progress ({backup_note}).")
                    sys.exit(1)
                print(f"[FAIL] #{movie_id} {title} ({release_year}) — {error_text}")
                failed_count += 1
            except Exception as exc:
                print(f"[FAIL] #{movie_id} {title} ({release_year}) — {type(exc).__name__}: {exc}")
                failed_count += 1

            time.sleep(REQUEST_DELAY_SECONDS)

    # 5. Back up (if not already present) and save updated CSV if any rows changed
    if csv_changed:
        created_backup = write_csv_safely(DATA_PATH, BACKUP_PATH, fieldnames, rows)
        if created_backup:
            print(f"\nBackup saved to: {BACKUP_PATH}")
        else:
            print(f"\nExisting backup preserved: {BACKUP_PATH}")
        print(f"Updated dataset: {DATA_PATH}")
    else:
        print("\nNo changes were needed in data/movies.csv.")

    # 6. Summary
    print("\n=== Summary ===")
    print(f"Downloaded : {downloaded_count}")
    print(f"Skipped    : {skipped_count}")
    print(f"No match   : {not_found_count}")
    print(f"Failed     : {failed_count}")


if __name__ == "__main__":
    main()
