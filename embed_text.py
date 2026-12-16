import json
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

INPUT_FILE = "tmdb_data_v2.jsonl"
VECTORS_FILE = "text_vectors.npy"
IDS_FILE = "text_vector_ids.npy"
MODEL_NAME = "all-MiniLM-L6-v2"


def load_movies(path):
    with open(path, encoding="utf-8") as f:
        records = [json.loads(line) for line in f]
    return pd.DataFrame([r for r in records if r["found"]])


def build_text(row):
    parts = [row["title"]]
    if row["genres"]:
        parts.append("Genres: " + ", ".join(row["genres"]))
    if row["directors"]:
        parts.append("Directed by " + ", ".join(row["directors"]))
    if row["cast"]:
        parts.append("Starring " + ", ".join(row["cast"]))
    if row["keywords"]:
        parts.append("Keywords: " + ", ".join(row["keywords"]))
    if row["overview"]:
        parts.append(row["overview"])
    return ". ".join(parts)


def main():
    movies = load_movies(INPUT_FILE)
    texts = movies.apply(build_text, axis=1).tolist()
    no_overview = (movies["overview"] == "").sum()
    print(f"{len(texts)} movies to embed ({no_overview} have no overview).")
    print("Example text:", texts[0][:300])

    model = SentenceTransformer(MODEL_NAME)
    vectors = model.encode(texts, batch_size=64, show_progress_bar=True,
                           normalize_embeddings=True)

    np.save(VECTORS_FILE, vectors.astype(np.float32))
    np.save(IDS_FILE, movies["movieId"].to_numpy())
    print(f"Saved {vectors.shape[0]} vectors, each with {vectors.shape[1]} numbers.")


if __name__ == "__main__":
    main()