import streamlit as st
import pandas as pd

from recommender import hybrid_recommend
from tmdb import get_movie_details

# =========================
# PAGE CONFIG
# =========================

st.set_page_config(
    page_title="Hybrid Movie Recommender",
    layout="wide"
)

# =========================
# TITLE
# =========================

st.title("🎬 Explainable Hybrid Movie Recommender")

st.write(
    "Get personalized movie recommendations using "
    "Content-Based Filtering + Collaborative Filtering (SVD)"
)

# =========================
# LOAD DATA
# =========================

movies = pd.read_csv("data/movies.csv")
ratings = pd.read_csv("data/ratings.csv")

# =========================
# SIDEBAR
# =========================

st.sidebar.header("📊 Dataset Statistics")

st.sidebar.metric(
    "Movies",
    len(movies)
)

st.sidebar.metric(
    "Users",
    ratings["userId"].nunique()
)

st.sidebar.metric(
    "Ratings",
    len(ratings)
)

# =========================
# USER INPUT
# =========================

movie = st.selectbox(
    "🎥 Select a Movie",
    sorted(movies["title"].tolist())
)

user_id = st.number_input(
    "👤 User ID",
    min_value=1,
    max_value=int(
        ratings["userId"].max()
    ),
    value=1
)

# =========================
# RECOMMEND BUTTON
# =========================

if st.button("🚀 Recommend Movies"):

    with st.spinner(
        "Generating recommendations..."
    ):

        recommendations = hybrid_recommend(
            movie,
            user_id,
            top_n=10
        )

    st.success(
        f"Top {len(recommendations)} recommendations"
    )

    # =========================
    # DISPLAY RECOMMENDATIONS
    # =========================

    for rec in recommendations:

        details = get_movie_details(
            rec["movieId"]
        )

        st.markdown("---")

        col1, col2 = st.columns(
            [1, 3]
        )

        # =====================
        # POSTER
        # =====================

        with col1:

            if (
                details
                and details["poster"]
            ):

                st.image(
                    details["poster"],
                    width=220
                )

            else:

                st.write(
                    "🎬 Poster not available"
                )

        # =====================
        # MOVIE DETAILS
        # =====================

        with col2:

            st.subheader(
                rec["title"]
            )

            st.write(
                f"🎭 Genres: {rec['genres']}"
            )

            st.write(
                f"⭐ Predicted Rating: "
                f"{rec['predicted_rating']}"
            )

            st.write(
                f"🔍 Similarity Score: "
                f"{rec['similarity']}"
            )

            st.write(
                f"🏆 Hybrid Score: "
                f"{rec['hybrid_score']}"
            )

            st.success(
                f"""
Why Recommended?

✓ Similar genres and tags

✓ Similar users liked it

✓ Predicted Rating:
{rec['predicted_rating']}/5

✓ Similarity Score:
{rec['similarity']}

✓ Hybrid Score:
{rec['hybrid_score']}
"""
            )

            if details:

                st.write(
                    f"📅 Release Date: "
                    f"{details['release_date']}"
                )

                st.write(
                    f"🌟 TMDB Rating: "
                    f"{details['tmdb_rating']}"
                )

                st.write(
                    details["overview"]
                )