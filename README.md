# Movie Recommender

Type in any movie and get 5 similar movies back, including movies that were
released after the training data was collected.

The project trains a small PyTorch model on the
[MovieLens](https://grouplens.org/datasets/movielens/) ratings dataset. Each
movie is described by its plot, genres, keywords, director and cast (fetched
from [TMDB](https://www.themoviedb.org/)), so the model can embed movies it has
never seen. Recommendations come from cosine similarity between movie
embeddings, blended with plain text similarity.

```
Movie: dune
  1. Dune: Part Three (2026)
  2. Dune (2021)
  3. Dune: Part Two (2024)
Pick 1-3 (Enter for 1), or 'r' to search again: 2
Found: Dune (2021), 4 known director/actor(s)
You might also like:
  0.714  Dune (1984)
  0.487  Star Wars: Episode III - Revenge of the Sith (2005)
  0.464  Chronicles of Riddick, The (2004)
  0.433  Planet of the Apes (2001)
  0.410  Mad Max: Fury Road (2015)
```

## How it works

```
links.csv ──► fetch_tmdb.py ──► tmdb_data_v2.jsonl (plot, genres, keywords, directors, cast)
                                      │
                                      ▼
                               embed_text.py ──► text vectors (384 numbers per movie)
                                                         │
ratings.csv ─────────────────────────────────────────────┤
                                                         ▼
                                                 prepare_data.py ──► train / test / cold-start splits
                                                                            │
                                                                            ▼
                                                                      train.py ──► model.pt
                                                                            │
                                                                            ▼
                                                                    recommend.py
```

1. **Describe every movie.** `fetch_tmdb.py` downloads each MovieLens movie's
   details from TMDB. `embed_text.py` turns them into one paragraph per movie
   and encodes it with a pretrained sentence model (`all-MiniLM-L6-v2`), giving
   384 numbers that capture what the movie is about.
2. **Learn from ratings.** `train.py` trains a model to predict how a user would
   rate a movie:
   - each **user** has a learned 32-number taste vector (a lookup table);
   - each **movie's** 32-number vector is *computed* by a small neural network
     (the movie encoder) from its text vector, plus the average of learned
     vectors for its known directors and actors;
   - predicted rating = user vector · movie vector + user bias + movie bias +
     people bias + global average.
   Because movie vectors are computed from descriptions rather than stored per
   movie, the model can embed any movie with a TMDB entry.
3. **Recommend.** `recommend.py` looks up the typed title on TMDB, lets the user
   pick from the top 3 matches, embeds the chosen movie with the trained model,
   and returns the 5 most similar movies (from MovieLens movies with at least 20
   ratings).

### Model details

| Setting | Value |
|---|---|
| Embedding size | 32 |
| Movie encoder | Linear(384 → 128) → ReLU → Dropout(0.3) → Linear(128 → 32) |
| People | Learned embeddings for directors and top-5 cast who appear in ≥ 3 training movies |
| Optimizer | AdamW, learning rate 1e-3, weight decay 0.05, batch size 1024 |
| Regularization | Dropout 0.3, Gaussian noise (std 0.02) on text vectors during training |
| Early stopping | On cold-validation RMSE, patience 5 |

## Evaluation

The ratings are split three ways:

- **Train** (~80% of ratings for normal movies): the only data the model learns from.
- **Test** (the other ~20%): ratings of movies the model has seen, but not these ratings.
- **Cold-start**: *every* rating of 200 randomly chosen movies (each with 20+ ratings)
  is hidden. These are split into **cold-val** (100 movies, used to decide when to
  stop training) and **cold-test** (100 movies, measured once at the end).

Cold-test is the honest measure of how well the model handles movies it has
never seen.

### What the experiments showed

- **Descriptions alone go a long way.** The text encoder beats the baseline by
  about 15% on seen movies and about 11% on unseen ones.
- **Early stopping on unseen movies matters.** When stopping was based on the
  test set, cold-start error got worse after about epoch 11 while test error kept
  improving: the encoder was learning to recognise individual movies' text vectors
  rather than general patterns. Stopping on cold-val fixed this.
- **Training settings were not the bottleneck.** Weight decay, a lower learning
  rate, dropout and input noise each changed cold-val by less than 0.01.
- **Names in the text didn't help, learned names did.** Adding "Directed by …,
  Starring …" to the paragraph changed nothing, because the sentence model treats
  names as plain words. Giving directors and actors their own learned embeddings
  gave the largest improvement: −0.033 on test and −0.011 on cold-val.
- **Lowest cold-val ≠ lowest cold-test.** With only 100 movies in each cold set,
  differences of ±0.01 are noise. Settings were always chosen by cold-val, and
  cold-test was only reported, never used to choose.

### Similarity: model only vs blend

Two similarity scores are available for each candidate:

- **Model:** cosine similarity between the trained 32-number embeddings
  (audience patterns learned from ratings).
- **Text:** cosine similarity between the raw 384-number sentence vectors
  (what the movie is about).

Both sets of embeddings are **centered** (the average candidate embedding is
subtracted) before comparing, which spread out scores that were otherwise all
squeezed between 0.80 and 0.93.

The model captures who enjoys a film; the text captures what it is about. Each
covers the other's blind spots. Text weights of 0.5, 0.6 and 0.7 were compared;
0.6 avoided most title-word coincidences (see below) while keeping the gains. This
was judged on six movies, so it is a sensible choice rather than a proven optimum.

### Movies outside the dataset

MovieLens (small) only contains ratings up to 2018, so films like *Oppenheimer*
(2023), *Past Lives* (2023) and *Sinners* (2025) are embedded purely from their
TMDB details. Movies like *Past Lives*, which have no director or actor that the model knows, give recommendations purely from the description.

## Limitations

- **Cold-start results are a little optimistic.** The hidden movies were chosen from
  movies with 20+ ratings, which tend to be well-known films with well-known casts
  (all 200 had at least one known director or actor). A debut film with an unknown
  cast gets no help from people embeddings.
- **Hub movies.** A few films (*The Evil Dead*, *Aeon Flux*, *Planet Terror*) appear
  for many unrelated queries. Blending in text similarity reduces this but doesn't
  remove it.
- **Word coincidences.** Text similarity sometimes matches words, not meaning:
  *Manhattan* for *Oppenheimer* (the Manhattan Project), and at higher text weights
  *Sin City* for *Sinners*.
- **Franchise lock-in.** For franchise films, all five recommendations can be the
  same franchise (*The Dark Knight* → five Batman films).
- **Rating predictions only work for MovieLens users.** Users are a lookup table, so
  the model cannot predict ratings for a new person. This doesn't affect movie
  recommendations, which only use the movie side.
- **Unreleased films** have sparse TMDB descriptions, which gives poor results.

## Setup

Requires Python 3.10+ and a free [TMDB API](https://developer.themoviedb.org/)
read access token.

1. Clone the repository and create a virtual environment:

   ```
   git clone https://github.com/ishanmurali1058/movie-recommender.git
   cd movie-recommender
   python -m venv venv
   ```

   Activate it with `venv\Scripts\Activate.ps1` (Windows) or
   `source venv/bin/activate` (macOS/Linux), then:

   ```
   pip install -r requirements.txt
   ```

2. Download **ml-latest-small.zip** from the
   [MovieLens datasets page](https://grouplens.org/datasets/movielens/) and unzip it
   into the project folder, so that `ml-latest-small/ratings.csv` exists.

3. Create a file named `.env` in the project folder containing:

   ```
   TMDB_TOKEN=your_tmdb_read_access_token
   ```

4. Run the pipeline in order:

   ```
   python fetch_tmdb.py      # downloads movie details (10-20 minutes)
   python embed_text.py      # builds text vectors (a few minutes)
   python prepare_data.py    # numbers users/movies/people and splits the data
   python train.py           # trains the model (about a minute on a CPU)
   python recommend.py       # type any movie to get recommendations
   ```

   `fetch_tmdb.py` can be stopped and rerun; it continues where it left off.

> **Note for users in India:** TMDB is blocked by some internet providers. If
> `fetch_tmdb.py` fails with a connection reset, switch your DNS to `1.1.1.1`, try a
> different network, or use Cloudflare WARP.

## Project structure

| File | Purpose |
|---|---|
| `recommender.py` | Version 1: item-based collaborative filtering with cosine similarity on centered ratings, blended with genre similarity. Kept as a baseline. |
| `fetch_tmdb.py` | Downloads plot, genres, keywords, directors and cast for each MovieLens movie |
| `embed_text.py` | Builds one paragraph per movie and encodes it with the sentence model |
| `prepare_data.py` | Numbers users, movies and people; creates train/test/cold-val/cold-test splits |
| `train.py` | Defines and trains the model, with early stopping on cold-val |
| `recommend.py` | Interactive recommender for any movie on TMDB |

Data files (`tmdb_data*.jsonl`, `*.npy`, `splits.npz`, `people_vocab.json`,
`model.pt`) are not included in the repository. Run the pipeline to recreate them.

## Data and attribution

This product uses the TMDB API but is not endorsed or certified by TMDB.

Ratings come from the MovieLens dataset, which is not redistributed here:

> F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and
> Context. *ACM Transactions on Interactive Intelligent Systems (TiiS)* 5, 4,
> Article 19.