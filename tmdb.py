import pandas as pd
import requests

API_KEY = "0b5c1cea84935e81ac414d37f796f0f5"

links = pd.read_csv("data/links.csv")


def get_movie_details(movie_id):

    row = links[
        links["movieId"] == movie_id
    ]

    if row.empty:
        return None

    tmdb_id = row.iloc[0]["tmdbId"]

    if pd.isna(tmdb_id):
        return None

    url = (
        f"https://api.themoviedb.org/3/movie/"
        f"{int(tmdb_id)}"
        f"?api_key={API_KEY}"
    )

    try:

        response = requests.get(
            url,
            timeout=10
        )

        if response.status_code != 200:
            return None

        data = response.json()

        poster_path = data.get(
            "poster_path"
        )

        return {

            "poster":
            f"https://image.tmdb.org/t/p/w500{poster_path}"
            if poster_path else None,

            "overview":
            data.get(
                "overview",
                "No overview available."
            ),

            "release_date":
            data.get(
                "release_date",
                "N/A"
            ),

            "tmdb_rating":
            data.get(
                "vote_average",
                0
            )

        }

    except:
        return None