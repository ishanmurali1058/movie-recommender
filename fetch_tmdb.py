import os
import json
import time
import pandas as pd
import requests
from dotenv import load_dotenv

DATA_FOLDER = "ml-latest-small"
OUTPUT_FILE = "tmdb_data_v2.jsonl"
NUM_CAST = 5
API_URL = "https://api.themoviedb.org/3/movie/{}"
DELAY = 0.05
MAX_RETRIES = 5


def load_token():
    load_dotenv()
    token = os.getenv("TMDB_TOKEN")
    if not token:
        raise SystemExit("TMDB_TOKEN not found. Put it in a .env file.")
    return token


def load_done_ids(path):
    done = set()
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                done.add(json.loads(line)["movieId"])
    return done


def fetch_movie(session, tmdb_id):
    failures = 0
    while True:
        try:
            response = session.get(API_URL.format(tmdb_id),
                                   params={"append_to_response": "keywords,credits"},
                                   timeout=10)
        except (requests.exceptions.ConnectionError,
                requests.exceptions.Timeout):
            failures += 1
            if failures > MAX_RETRIES:
                raise
            time.sleep(2 * failures)
            continue
        if response.status_code == 429:
            time.sleep(int(response.headers.get("Retry-After", 2)))
            continue
        if response.status_code == 404:
            return None
        response.raise_for_status()
        return response.json()


def extract_fields(movie_id, data):
    credits = data.get("credits", {})
    return {
        "movieId": movie_id,
        "found": True,
        "tmdbId": data["id"],
        "title": data.get("title", ""),
        "overview": data.get("overview") or "",
        "genres": [g["name"] for g in data.get("genres", [])],
        "keywords": [k["name"] for k in
                     data.get("keywords", {}).get("keywords", [])],
        "directors": [c["name"] for c in credits.get("crew", [])
                      if c.get("job") == "Director"],
        "cast": [c["name"] for c in credits.get("cast", [])[:NUM_CAST]],
    }


def main():
    token = load_token()
    links = pd.read_csv(f"{DATA_FOLDER}/links.csv").dropna(subset=["tmdbId"])
    done = load_done_ids(OUTPUT_FILE)
    todo = links[~links["movieId"].isin(done)]
    print(f"{len(done)} already saved, {len(todo)} to fetch.")

    session = requests.Session()
    session.headers["Authorization"] = f"Bearer {token}"

    missing = 0
    with open(OUTPUT_FILE, "a", encoding="utf-8") as out:
        for i, row in enumerate(todo.itertuples(index=False), start=1):
            movie_id = int(row.movieId)
            data = fetch_movie(session, int(row.tmdbId))
            if data is None:
                record = {"movieId": movie_id, "found": False}
                missing += 1
            else:
                record = extract_fields(movie_id, data)
            out.write(json.dumps(record) + "\n")
            if i % 100 == 0:
                out.flush()
                print(f"  {i}/{len(todo)} done")
            time.sleep(DELAY)

    print(f"Finished. {missing} movies were not found on TMDB.")


if __name__ == "__main__":
    main()