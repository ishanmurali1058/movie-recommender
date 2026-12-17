import json
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import requests
from sentence_transformers import SentenceTransformer

from fetch_tmdb import load_token, fetch_movie, extract_fields
from embed_text import build_text, MODEL_NAME
from prepare_data import MAX_DIRECTORS, MAX_CAST
from train import Recommender, MODEL_FILE

DATA_FOLDER = "ml-latest-small"
TMDB_FILE = "tmdb_data_v2.jsonl"
SEARCH_URL = "https://api.themoviedb.org/3/search/movie"
MIN_RATINGS = 20
TOP_N = 5
NUM_MATCHES = 3
CENTER = True
MODE = "blend"
TEXT_WEIGHT = 0.6


def load_model(text_dim):
    data = np.load("splits.npz")
    model = Recommender(int(data["num_users"]), int(data["num_people"]),
                        text_dim, 0.0)
    model.load_state_dict(torch.load(MODEL_FILE))
    model.eval()
    return model, data["movie_people"]


def embed_movies(model, text, people):
    with torch.no_grad():
        return model.movie_encoder(text) + model.people_emb(people)


def prepare_for_cosine(emb, mean):
    if CENTER:
        emb = emb - mean
    return F.normalize(emb, dim=1)


def load_candidates(model, text_vectors, movie_people):
    ids = np.load("text_vector_ids.npy")
    counts = pd.read_csv(f"{DATA_FOLDER}/ratings.csv")["movieId"].value_counts()
    keep = np.array([counts.get(i, 0) >= MIN_RATINGS for i in ids])

    titles = pd.read_csv(f"{DATA_FOLDER}/movies.csv").set_index("movieId")["title"]
    tmdb_ids = {}
    with open(TMDB_FILE, encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            if record["found"]:
                tmdb_ids[record["movieId"]] = record["tmdbId"]

    candidates = pd.DataFrame({"movieId": ids[keep]})
    candidates["title"] = candidates["movieId"].map(titles)
    candidates["tmdbId"] = candidates["movieId"].map(tmdb_ids)

    emb = embed_movies(model, text_vectors[keep],
                       torch.from_numpy(movie_people[keep]))
    return candidates, emb, text_vectors[keep]


def people_row(record, person_index):
    names = ["D:" + n for n in record["directors"][:MAX_DIRECTORS]]
    names += ["A:" + n for n in record["cast"][:MAX_CAST]]
    known = [person_index[n] for n in names if n in person_index]
    row = np.zeros(MAX_DIRECTORS + MAX_CAST, dtype=np.int64)
    row[:len(known)] = known
    return row, len(known)


def search_tmdb(session, query):
    response = session.get(SEARCH_URL, params={"query": query}, timeout=10)
    response.raise_for_status()
    results = response.json().get("results", [])
    return results[:NUM_MATCHES]


def choose_movie(results):
    for n, r in enumerate(results, start=1):
        year = (r.get("release_date") or "????")[:4]
        print(f"  {n}. {r.get('title', '?')} ({year})")
    while True:
        choice = input(f"Pick 1-{len(results)} (Enter for 1), "
                       "or 'r' to search again: ").strip().lower()
        if choice == "r":
            return None
        if choice == "":
            return results[0]
        if choice.isdigit() and 1 <= int(choice) <= len(results):
            return results[int(choice) - 1]
        print("Please type one of the numbers shown, or 'r'.")


def main():
    token = load_token()
    session = requests.Session()
    session.headers["Authorization"] = f"Bearer {token}"

    text_vectors = torch.from_numpy(np.load("text_vectors.npy"))
    model, movie_people = load_model(text_vectors.shape[1])
    candidates, cand_raw, cand_text_raw = load_candidates(model, text_vectors,
                                                          movie_people)
    mean = cand_raw.mean(dim=0)
    cand_emb = prepare_for_cosine(cand_raw, mean)
    text_mean = cand_text_raw.mean(dim=0)
    cand_text = prepare_for_cosine(cand_text_raw, text_mean)

    with open("people_vocab.json", encoding="utf-8") as f:
        person_index = {name: i + 1 for i, name in enumerate(json.load(f))}
    text_model = SentenceTransformer(MODEL_NAME)

    print(f"Ready ({MODE} mode): recommending from {len(candidates)} movies. "
          "Type any movie, or 'quit' to exit.")
    while True:
        query = input("\nMovie: ").strip()
        if query.lower() == "quit":
            break
        if not query:
            continue

        results = search_tmdb(session, query)
        if not results:
            print("TMDB has no movie by that name. Try another spelling.")
            continue
        result = choose_movie(results)
        if result is None:
            continue
        data = fetch_movie(session, result["id"])
        if data is None:
            print("Couldn't load that movie's details from TMDB.")
            continue
        record = extract_fields(0, data)
        year = (data.get("release_date") or "????")[:4]

        text_vec = text_model.encode([build_text(record)],
                                     normalize_embeddings=True).astype(np.float32)
        people, num_known = people_row(record, person_index)
        query_raw = embed_movies(model, torch.from_numpy(text_vec),
                                 torch.from_numpy(people).unsqueeze(0))
        query_emb = prepare_for_cosine(query_raw, mean)

        scores = (cand_emb @ query_emb[0]).numpy()
        if MODE == "blend":
            query_text = prepare_for_cosine(torch.from_numpy(text_vec), text_mean)
            text_scores = (cand_text @ query_text[0]).numpy()
            scores = (1 - TEXT_WEIGHT) * scores + TEXT_WEIGHT * text_scores
        scores[(candidates["tmdbId"] == record["tmdbId"]).to_numpy()] = -np.inf
        top = np.argsort(-scores)[:TOP_N]

        print(f"Found: {record['title']} ({year}), "
              f"{num_known} known director/actor(s)")
        print("You might also like:")
        for i in top:
            print(f"  {scores[i]:.3f}  {candidates['title'].iloc[i]}")


if __name__ == "__main__":
    main()