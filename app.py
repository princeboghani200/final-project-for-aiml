import os
import json
from typing import List, Dict, Any, Tuple

import streamlit as st
import pandas as pd
from dotenv import load_dotenv

from services.omdb_client import OMDbClient
from recommender import (
    ensure_catalog,
    compute_recommendations,
    find_similar_movies,
    top_movies_by_genre,
    AVAILABLE_GENRES,
)


APP_TITLE = "Movie Recommendation System"
CATALOG_PATH = os.path.join("data", "movies_catalog.json")


def load_catalog_df() -> pd.DataFrame:
    # Load .env so OMDB_API_KEY can be read from an environment file
    load_dotenv()
    if not os.path.exists(CATALOG_PATH):
        return pd.DataFrame()
    with open(CATALOG_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    return pd.DataFrame(data)


def sidebar_preferences() -> Tuple[List[str], List[str], List[str], int, float, float]:
    st.sidebar.header("Your Preferences")

    # Favorite Genres
    st.sidebar.subheader("Favorite Genres")
    st.sidebar.caption("Select your favorite genres:")
    selected_genres = st.sidebar.multiselect(
        label="",
        options=sorted(AVAILABLE_GENRES),
        default=["Action", "Adventure", "Biography"],
        key="genres",
    )

    # Favorite Actors
    st.sidebar.subheader("Favorite Actors")
    st.sidebar.caption("Enter your favorite actors (comma-separated):")
    actors_text = st.sidebar.text_input(
        label="",
        value="",
        placeholder="e.g., Leonardo DiCaprio, Tom Hanks",
        key="actors",
    )
    favorite_actors = [a.strip() for a in actors_text.split(",") if a.strip()]

    # Favorite Directors
    st.sidebar.subheader("Favorite Directors")
    st.sidebar.caption("Enter your favorite directors (comma-separated):")
    directors_text = st.sidebar.text_input(
        label="",
        value="",
        placeholder="e.g., Christopher Nolan, Quentin Tarantino",
        key="directors",
    )
    favorite_directors = [d.strip() for d in directors_text.split(",") if d.strip()]

    # Recommendation Settings
    st.sidebar.subheader("Recommendation Settings")
    num_recs = int(
        st.sidebar.slider(
            "Number of recommendations:", min_value=5, max_value=50, value=10, step=1
        )
    )
    imdb_weight = float(
        st.sidebar.slider(
            "IMDB Rating Weight:", min_value=0.0, max_value=1.0, value=0.7, step=0.05
        )
    )
    pref_weight = float(
        st.sidebar.slider(
            "Preference Match Weight:", min_value=0.0, max_value=1.0, value=0.3, step=0.05
        )
    )

    return selected_genres, favorite_actors, favorite_directors, num_recs, imdb_weight, pref_weight


def main() -> None:
    st.set_page_config(page_title=APP_TITLE, page_icon="🎬", layout="wide")
    st.title("🎬 Movie Recommendation System")
    st.write(
        "Get personalized movie recommendations based on your taste and IMDB ratings!"
    )

    (
        selected_genres,
        favorite_actors,
        favorite_directors,
        num_recs,
        imdb_weight,
        pref_weight,
    ) = sidebar_preferences()

    # API Key Input (hidden by default)
    # Provide a sidebar toggle so the key input isn't shown unless the user wants it.
    show_api_input = st.sidebar.checkbox(
        "Show OMDb API key input",
        value=False,
        help="Toggle to show the OMDb API key input field in the main area.",
        key="show_api_input",
    )

    if show_api_input:
        st.info(
            "Enter your OMDb API key to fetch and refresh movie data. "
            "You can get a free key from `https://www.omdbapi.com/apikey.aspx`."
        )
        # Pre-fill from environment or Streamlit secrets if available
        prefill_key = os.getenv("OMDB_API_KEY", st.secrets.get("OMDB_API_KEY", ""))
        api_key = st.text_input("OMDb API Key", type="password", value=prefill_key)
    else:
        # read from environment / secrets but don't show the input field
        api_key = os.getenv("OMDB_API_KEY", st.secrets.get("OMDB_API_KEY", ""))

    client = OMDbClient(api_key=api_key.strip() if api_key else None)

    # Ensure catalog exists / refresh
    with st.expander("Dataset and Caching", expanded=False):
        st.write(
            "The app maintains a local cached catalog of movies. "
            "Use the controls below to create or refresh it."
        )
        # dataset controls
        pages = int(st.slider("Pages per token (larger = more movies, slower)", 3, 20, 10))
        use_ext = st.checkbox("Use extended token set (broader discovery)", value=True)
        use_seed = st.checkbox("Include curated Top movies seed", value=True)
        # Either upload a CSV or pick one that already exists in data/
        upload_titles = []
        existing_csvs = []
        try:
            os.makedirs("data", exist_ok=True)
            existing_csvs = [f for f in os.listdir("data") if f.lower().endswith(".csv")]
        except Exception:
            existing_csvs = []

        csv_source = st.radio(
            "Choose CSV source (optional):",
            options=["Upload new CSV", "Use CSV from data/"],
            index=0 if True else 1,
            horizontal=True,
        )

        if csv_source == "Upload new CSV":
            uploaded = st.file_uploader("Upload CSV of movie titles (one per line or with a 'title' column)", type=["csv"], accept_multiple_files=False)
            if uploaded is not None:
                try:
                    df_up = pd.read_csv(uploaded)
                    if "title" in {c.lower() for c in df_up.columns}:
                        title_col = [c for c in df_up.columns if c.lower() == "title"][0]
                        upload_titles = [str(t) for t in df_up[title_col].dropna().astype(str).tolist()]
                    else:
                        upload_titles = [str(t) for t in df_up.iloc[:, 0].dropna().astype(str).tolist()]
                    st.caption(f"Loaded {len(upload_titles)} titles from uploaded CSV.")
                except Exception as e:
                    st.error(f"Failed to parse uploaded CSV: {e}")
                    upload_titles = []
        else:
            if not existing_csvs:
                st.info("No CSVs found in data/. You can place a CSV there and reopen this panel.")
            else:
                pick = st.selectbox("Pick a CSV from data/", options=existing_csvs)
                if pick:
                    try:
                        df_up = pd.read_csv(os.path.join("data", pick))
                        if "title" in {c.lower() for c in df_up.columns}:
                            title_col = [c for c in df_up.columns if c.lower() == "title"][0]
                            upload_titles = [str(t) for t in df_up[title_col].dropna().astype(str).tolist()]
                        else:
                            upload_titles = [str(t) for t in df_up.iloc[:, 0].dropna().astype(str).tolist()]
                        st.caption(f"Loaded {len(upload_titles)} titles from data/{pick}.")
                    except Exception as e:
                        st.error(f"Failed to read data/{pick}: {e}")
                        upload_titles = []

        col_a, col_b = st.columns([1, 1])
        with col_a:
            if st.button("Build/Refresh Catalog", use_container_width=True, type="primary", disabled=not client.is_configured):
                with st.spinner("Building catalog from OMDb (this may take a few minutes on first run)..."):
                    created, total = ensure_catalog(
                        client,
                        CATALOG_PATH,
                        pages_per_token=pages,
                        use_extended_tokens=use_ext,
                        include_curated_seed=use_seed,
                        uploaded_titles=upload_titles,
                    )
                st.success(f"Catalog updated. {created} new movies added. Total in catalog: {total}.")
        with col_b:
            if st.button("Clear Local Catalog", use_container_width=True):
                if os.path.exists(CATALOG_PATH):
                    os.remove(CATALOG_PATH)
                    st.warning("Local catalog cleared.")
                else:
                    st.info("Catalog file not found.")

    df_catalog = load_catalog_df()
    if df_catalog.empty:
        st.warning(
            "Catalog is empty. Provide your OMDb API key and click 'Build/Refresh Catalog' to get started."
        )
        st.stop()

    # Main actions
    st.subheader("🍿 Your Personalized Recommendations")
    if st.button("Get Recommendations", type="primary", icon=":material/recommend:"):
        with st.spinner("Computing recommendations..."):
            recs = compute_recommendations(
                df_catalog,
                preferred_genres=selected_genres,
                preferred_actors=favorite_actors,
                preferred_directors=favorite_directors,
                num_recommendations=num_recs,
                imdb_weight=imdb_weight,
                preference_weight=pref_weight,
            )
        st.dataframe(recs[["Title", "Year", "imdbRating", "Genres", "Actors", "Director", "Score"]], use_container_width=True)

    st.subheader("🧭 Quick Actions")
    left, right = st.columns([1, 1])

    with left:
        st.markdown("### 🔎 Find Similar Movies")
        titles = df_catalog["Title"].tolist()
        base_title = st.selectbox("Select a movie to find similar ones:", options=sorted(titles))
        if st.button("Find Similar"):
            with st.spinner("Finding similar movies..."):
                sims = find_similar_movies(df_catalog, base_title, top_k=10)
            st.dataframe(sims[["Title", "Year", "imdbRating", "Genres", "Similarity"]], use_container_width=True)

    with right:
        st.markdown("### 🎭 Top Movies by Genre")
        genre = st.selectbox("Select a genre:", options=sorted(AVAILABLE_GENRES))
        if st.button("Get Top Movies"):
            with st.spinner("Fetching top rated movies..."):
                top_df = top_movies_by_genre(df_catalog, genre, top_k=15)
            st.dataframe(top_df[["Title", "Year", "imdbRating", "Genres"]], use_container_width=True)

    st.caption("Data source: OMDb API. This app caches responses locally in the `data/` directory.")


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    main()


