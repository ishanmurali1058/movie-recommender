import json
from collections import Counter

import numpy as np
import pandas as pd

DATA_FOLDER = "ml-latest-small"
TMDB_FILE = "tmdb_data_v2.jsonl"
SPLITS_FILE = "splits.npz"
PEOPLE_FILE = "people_vocab.json"
TEST_FRACTION = 0.2
NUM_COLD_MOVIES = 200
MIN_RATINGS_FOR_COLD = 20
MIN_PERSON_MOVIES = 3
MAX_DIRECTORS = 2
MAX_CAST = 5
SEED = 42


def to_arrays(df, name):
    return {
        f"{name}_users": df["user_idx"].to_numpy(),
        f"{name}_movies": df["movie_idx"].to_numpy(),
        f"{name}_ratings": df["rating"].to_numpy(dtype=np.float32),
    }


def load_people(path):
    people = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            if record["found"]:
                names = ["D:" + n for n in record["directors"][:MAX_DIRECTORS]]
                names += ["A:" + n for n in record["cast"][:MAX_CAST]]
                people[record["movieId"]] = names
    return people


def build_people_arrays(vector_ids, people, warm_movie_ids):
    counts = Counter()
    for movie_id in warm_movie_ids:
        counts.update(set(people.get(movie_id, [])))
    vocab = sorted(name for name, c in counts.items() if c >= MIN_PERSON_MOVIES)
    person_index = {name: i + 1 for i, name in enumerate(vocab)}

    movie_people = np.zeros((len(vector_ids), MAX_DIRECTORS + MAX_CAST),
                            dtype=np.int64)
    for row, movie_id in enumerate(vector_ids):
        known = [person_index[n] for n in people.get(movie_id, [])
                 if n in person_index]
        movie_people[row, :len(known)] = known
    return movie_people, vocab


def main():
    rng = np.random.default_rng(SEED)
    ratings = pd.read_csv(f"{DATA_FOLDER}/ratings.csv")
    vector_ids = np.load("text_vector_ids.npy")

    movie_index = pd.Series(np.arange(len(vector_ids)), index=vector_ids)
    ratings = ratings[ratings["movieId"].isin(movie_index.index)].copy()
    ratings["movie_idx"] = ratings["movieId"].map(movie_index)

    user_ids = np.sort(ratings["userId"].unique())
    user_index = pd.Series(np.arange(len(user_ids)), index=user_ids)
    ratings["user_idx"] = ratings["userId"].map(user_index)

    counts = ratings.groupby("movieId").size()
    eligible = counts[counts >= MIN_RATINGS_FOR_COLD].index.to_numpy()
    cold_movies = rng.choice(eligible, size=NUM_COLD_MOVIES, replace=False)
    half = NUM_COLD_MOVIES // 2
    cold_val = ratings[ratings["movieId"].isin(cold_movies[:half])]
    cold_test = ratings[ratings["movieId"].isin(cold_movies[half:])]
    warm = ratings[~ratings["movieId"].isin(cold_movies)]

    is_test = rng.random(len(warm)) < TEST_FRACTION
    train = warm[~is_test]
    test = warm[is_test]

    people = load_people(TMDB_FILE)
    movie_people, vocab = build_people_arrays(vector_ids, people,
                                              warm["movieId"].unique())
    with open(PEOPLE_FILE, "w", encoding="utf-8") as f:
        json.dump(vocab, f)

    np.savez(SPLITS_FILE,
             **to_arrays(train, "train"),
             **to_arrays(test, "test"),
             **to_arrays(cold_val, "cold_val"),
             **to_arrays(cold_test, "cold_test"),
             num_users=len(user_ids),
             movie_people=movie_people,
             num_people=len(vocab) + 1)

    cold_rows = movie_index[cold_movies].to_numpy()
    cold_with_people = (movie_people[cold_rows] > 0).any(axis=1).mean()

    print(f"Users: {len(user_ids)}, movies with text vectors: {len(vector_ids)}")
    print(f"Train ratings: {len(train)}")
    print(f"Test ratings: {len(test)}")
    print(f"Cold-validation ratings: {len(cold_val)} (from {half} hidden movies)")
    print(f"Cold-test ratings: {len(cold_test)} (from {NUM_COLD_MOVIES - half} hidden movies)")
    print(f"People with a learned embedding: {len(vocab)}")
    print(f"Hidden movies with at least one known person: {cold_with_people:.0%}")


if __name__ == "__main__":
    main()