import sys
import difflib
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

MIN_RATINGS = 50
TOP_N = 5
GENRE_WEIGHT = 0.2


def load_data(folder):
    ratings = pd.read_csv(f"{folder}/ratings.csv")
    movies = pd.read_csv(f"{folder}/movies.csv")
    return ratings, movies


def center_ratings(ratings):
    user_means = ratings.groupby("userId")["rating"].transform("mean")
    ratings = ratings.copy()
    ratings["centered"] = ratings["rating"] - user_means
    return ratings


def filter_movies(ratings, min_ratings):
    counts = ratings.groupby("movieId").size()
    popular_ids = counts[counts >= min_ratings].index
    return ratings[ratings["movieId"].isin(popular_ids)]


def build_matrix(ratings):
    return ratings.pivot_table(index="movieId", columns="userId",
                               values="centered", fill_value=0)


def build_similarity(matrix):
    sim = cosine_similarity(matrix.values)
    return pd.DataFrame(sim, index=matrix.index, columns=matrix.index)


def build_genre_similarity(movies, movie_ids):
    genres = movies.set_index("movieId")["genres"].str.get_dummies(sep="|")
    genres = genres.drop(columns="(no genres listed)", errors="ignore")
    genres = genres.loc[movie_ids]
    sim = cosine_similarity(genres.values)
    return pd.DataFrame(sim, index=movie_ids, columns=movie_ids)


def find_movie(query, titles):
    lowered = titles.str.lower()
    matches = difflib.get_close_matches(query.lower(), lowered.tolist(),
                                        n=1, cutoff=0.5)
    if not matches:
        return None
    return lowered[lowered == matches[0]].index[0]


def recommend(movie_id, sim, titles, top_n):
    scores = sim[movie_id].drop(movie_id)
    best = scores.sort_values(ascending=False).head(top_n)
    return [(titles[mid], score) for mid, score in best.items()]


def main():
    folder = sys.argv[1] if len(sys.argv) > 1 else "ml-latest-small"
    ratings, movies = load_data(folder)
    ratings = center_ratings(ratings)
    ratings = filter_movies(ratings, MIN_RATINGS)
    matrix = build_matrix(ratings)
    rating_sim = build_similarity(matrix)
    genre_sim = build_genre_similarity(movies, matrix.index)
    sim = (1 - GENRE_WEIGHT) * rating_sim + GENRE_WEIGHT * genre_sim

    titles = movies.set_index("movieId")["title"]
    titles = titles[titles.index.isin(matrix.index)]

    print(f"Ready: {len(titles)} movies loaded. Type a movie, or 'quit' to exit.")
    while True:
        query = input("\nMovie: ").strip()
        if query.lower() == "quit":
            break
        if not query:
            continue
        movie_id = find_movie(query, titles)
        if movie_id is None:
            print("Couldn't find that movie. Try a different spelling.")
            continue
        print(f"Because you liked {titles[movie_id]}:")
        for title, score in recommend(movie_id, sim, titles, TOP_N):
            print(f"  {score:.3f}  {title}")


if __name__ == "__main__":
    main()