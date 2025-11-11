## Movie Recommendation System – Project Report

### 1. Project Overview
This project delivers a Streamlit web app that recommends movies by combining IMDB ratings with user preferences (genres, actors, directors). Data is retrieved from the OMDb API and cached locally to speed up subsequent runs. Users can enlarge and enrich the dataset using configurable discovery parameters and by supplying CSV files of titles.

- Tech stack: Python, Streamlit, Requests, NumPy/Pandas, scikit‑learn, Tenacity
- Data source: OMDb (`https://www.omdbapi.com/`)
- Caching: Local JSON file at `data/movies_catalog.json`

Key capabilities:
- Weighted recommendation score (IMDB rating + preference match)
- Similar movie search via TF‑IDF and cosine similarity
- Top‑by‑genre explorer
- Flexible dataset builder (token search depth, curated seed, CSV ingestion)


### 2. System Architecture
- UI: `app.py` (Streamlit) – controls, actions, and data display
- API Client: `services/omdb_client.py` – OMDb search, details, retries, catalog harvesting
- Recommendation Core: `recommender.py` – catalog normalization, scoring, similarity, top‑genre
- Storage: `data/movies_catalog.json` – local cache


### 3. Data Pipeline
1) Discovery and harvest
   - Search OMDb with a list of tokens across multiple pages to discover `imdbID`s
   - Optionally hydrate curated titles and/or user‑provided CSV titles
   - Fetch full details per `imdbID`
2) Normalization
   - Parse fields, standardize genres/actors/directors, coerce numeric ratings
   - Persist to `data/movies_catalog.json` (merge+dedupe by `imdbID`)
3) Consumption
   - Load cached catalog into a DataFrame for scoring, similarity, and filtering


### 4. Recommendation Algorithm
Inputs:
- User preferences: preferred genres, actors, directors
- Weights: `imdb_weight` (α), `preference_weight` (β)
- Catalog entries with fields: `imdbRating`, `Genres`, `Actors`, `Director`

Scoring:
- Normalize IMDB rating: `imdb_norm = imdbRating / 10`
- Compute preference match in [0, 1] by averaging 3 components:
  - Genre overlap fraction
  - Actor overlap fraction
  - Director overlap fraction
- Normalize weights so `α + β = 1`
- Final score: `Score = α * imdb_norm + β * preference_match`
- Rank by `Score` (then `imdbRating`) and return top‑N

Pseudocode:
```text
function compute_recommendations(df, prefs, α, β, N):
    df = df where imdbRating is valid
    for each movie m in df:
        m.imdb_norm = m.imdbRating / 10
        m.pref_match = average(
            overlap(m.genres, prefs.genres),
            overlap(m.actors, prefs.actors),
            overlap(m.directors, prefs.directors)
        )
        // normalize weights
        s = α + β ; α = α / s ; β = β / s
        m.Score = α * m.imdb_norm + β * m.pref_match
    return top N movies by Score desc, imdbRating desc
```


### 5. Similarity Search Algorithm
- Build TF‑IDF matrix over `Plot + Genres` for all movies.
- For a chosen base title, compute cosine similarity with all others.
- Rank by similarity (then IMDB rating), exclude the base item, return top‑K.

Pseudocode:
```text
function find_similar_movies(df, base_title, K):
    V, M = tfidf(df["Plot"] + " " + df["Genres"])
    idx = index where df.Title == base_title
    sims = cosine(M[idx], M)
    return top K movies by sims desc, imdbRating desc excluding base
```


### 6. Flowchart
```mermaid
flowchart TD
    A[Start App] --> B[Load .env / secrets for OMDb key]
    B --> C{Catalog exists?}
    C -- No --> D[Build/Refresh Catalog]
    D --> D1[User options: pages per token, extended tokens, curated seed, CSV titles]
    D1 --> D2[Harvest via OMDb: token search, seeds, CSV]
    D2 --> D3[Normalize & merge into data/movies_catalog.json]
    C -- Yes --> E[Load catalog DataFrame]
    D3 --> E[Load catalog DataFrame]
    E --> F[User sets preferences & weights]
    F --> G[Compute recommendations]
    E --> H[User picks base movie]
    H --> I[TF-IDF + cosine -> similar movies]
    E --> J[User picks genre]
    J --> K[Filter and sort -> top by genre]
    G --> L[Display Results]
    I --> L[Display Results]
    K --> L[Display Results]
    L --> M[End]
```


### 7. Evaluation and Quality
- Basic quality filter keeps movies with `imdbRating >= 6.0` during ingestion.
- Dataset diversity can be increased by:
  - Raising “pages per token”
  - Enabling “extended tokens”
  - Including curated seeds
  - Importing domain‑specific CSV title lists


### 8. How to Use
1) Provide OMDb key via environment/secrets or toggle and paste it.
2) Open “Dataset and Caching”:
   - Adjust discovery options and/or select your CSV in `data/`
   - Click “Build/Refresh Catalog” once; subsequent runs are cached
3) Set preferences and weights in the sidebar and click “Get Recommendations”.
4) Try “Find Similar Movies” and “Top Movies by Genre” quick actions.


### 9. Future Enhancements
- Add poster grid and details panel
- Add export to CSV/Excel for recommendation results
- Diversify score with vote count, recency, and content‑based embeddings
- Persist multiple catalogs and allow quick switching


### 10. References
- OMDb API docs: `https://www.omdbapi.com/`
- scikit‑learn: TF‑IDF Vectorizer and cosine similarity


