## 🎬 Movie Recommendation System (Python + Streamlit)

A lightweight movie recommendation web app powered by OMDb data and IMDB ratings. Users select genres, favorite actors and directors, and tune weights to get personalized picks. Includes quick actions for finding similar movies and browsing top movies by genre.

### Features
- Personalized recommendations combining IMDB score and preference match
- Local cached catalog of movies built via OMDb searches
- Find similar movies using TF‑IDF on plots and genres
- Top movies by selected genre
- One‑file deploy via Streamlit

### Prerequisites
- Python 3.9+
- OMDb API key (get one at `https://www.omdbapi.com/apikey.aspx`)

### Setup
```bash
pip install -r requirements.txt
```

Set your API key (optional but recommended):
```bash
$env:OMDB_API_KEY="your_key_here"  # PowerShell (Windows)
# or
export OMDB_API_KEY="your_key_here"  # macOS/Linux
```

### Run
```bash
streamlit run app.py
```

Open the app in your browser, enter your OMDb API key if not set in env, and click “Build/Refresh Catalog”. Then use “Get Recommendations”.

### Project Report
- See the full write‑up with algorithm details and flowchart in:
  - `docs/PROJECT_REPORT.md`

### Project Structure
```
app.py                      # Streamlit UI and wiring
recommender.py              # Recommendation logic and catalog management (richer fields)
services/omdb_client.py     # OMDb API client with retries and harvesting
data/                       # Local cache (auto-created)
requirements.txt
README.md
```

### Building a richer dataset
- In “Dataset and Caching”, you can:
  - Increase “Pages per token” to discover more movies.
  - Enable “Extended token set” for broader discovery.
  - Include a curated seed of top movies for high-quality metadata.
  - Upload your own CSV of titles (either a single column or with a `title` column), or select an existing CSV from the `data/` folder.
- The builder merges new movies into `data/movies_catalog.json` and keeps existing entries.

### Notes
- The first catalog build may take a few minutes. Subsequent runs are fast thanks to caching in `data/movies_catalog.json`.
- This project uses a heuristic to harvest a broad catalog from OMDb via common search tokens; you can rebuild anytime for freshness.

### License
MIT


