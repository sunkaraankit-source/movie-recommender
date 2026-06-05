import pandas as pd
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# =========================
# LOAD DATA
# =========================

movies = pd.read_csv("data/movies.csv")
ratings = pd.read_csv("data/ratings.csv")
tags = pd.read_csv("data/tags.csv")
links = pd.read_csv("data/links.csv")

# =========================
# PROCESS TAGS
# =========================

tag_data = (
    tags.groupby("movieId")["tag"]
    .apply(lambda x: " ".join(x.astype(str)))
    .reset_index()
)

movies = movies.merge(
    tag_data,
    on="movieId",
    how="left"
)

movies["tag"] = movies["tag"].fillna("")

# =========================
# CREATE FEATURES
# =========================

movies["features"] = (
    movies["genres"]
    + " "
    + movies["tag"]
)

# =========================
# TF-IDF
# =========================

tfidf = TfidfVectorizer(
    stop_words="english"
)

tfidf_matrix = tfidf.fit_transform(
    movies["features"]
)

# =========================
# COSINE SIMILARITY
# =========================

cosine_sim = cosine_similarity(
    tfidf_matrix,
    tfidf_matrix
)

# =========================
# TITLE -> INDEX MAPPING
# =========================

indices = pd.Series(
    movies.index,
    index=movies["title"]
).drop_duplicates()

# =========================
# LOAD TRAINED SVD MODEL
# =========================

svd = joblib.load(
    "models/svd_model.pkl"
)

# =========================
# HYBRID RECOMMENDER
# =========================

def hybrid_recommend(
    title,
    user_id=1,
    top_n=10
):

    if title not in indices:
        return []

    idx = indices[title]

    sim_scores = list(
        enumerate(
            cosine_sim[idx]
        )
    )

    sim_scores = sorted(
        sim_scores,
        key=lambda x: x[1],
        reverse=True
    )

    recommendations = []

    # Skip first movie (same movie)
    for movie_idx, similarity in sim_scores[1:150]:

        movie_id = movies.iloc[
            movie_idx
        ]["movieId"]

        predicted_rating = (
            svd.predict(
                user_id,
                movie_id
            ).est
        )

        hybrid_score = (
            0.6 * similarity
            +
            0.4 * (
                predicted_rating / 5
            )
        )

        recommendations.append({

            "movieId": movie_id,

            "title":
            movies.iloc[movie_idx]["title"],

            "genres":
            movies.iloc[movie_idx]["genres"],

            "similarity":
            round(float(similarity), 2),

            "predicted_rating":
            round(float(predicted_rating), 2),

            "hybrid_score":
            round(float(hybrid_score), 2)

        })

    recommendations = sorted(
        recommendations,
        key=lambda x: x["hybrid_score"],
        reverse=True
    )

    return recommendations[:top_n]


# =========================
# TEST
# =========================

if __name__ == "__main__":

    recs = hybrid_recommend(
        "Toy Story (1995)",
        user_id=1,
        top_n=5
    )

    for movie in recs:

        print(
            movie["title"],
            "| Rating:",
            movie["predicted_rating"],
            "| Similarity:",
            movie["similarity"]
        )