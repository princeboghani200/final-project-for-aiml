import os
from services.omdb_client import OMDbClient
from recommender import ensure_catalog

CATALOG_PATH = os.path.join("data", "movies_catalog.json")

if __name__ == '__main__':
    api_key = os.getenv("OMDB_API_KEY")
    client = OMDbClient(api_key=api_key)
    print("OMDb configured:", client.is_configured)
    if not client.is_configured:
        print("Set OMDB_API_KEY in environment to run a harvest.")
        raise SystemExit(1)

    # perform a small harvest: low pages_per_token to limit API usage
    pages = 2
    print(f"Starting harvest (pages_per_token={pages}) — this may take a while...")
    created, total = ensure_catalog(client, CATALOG_PATH, pages_per_token=pages, include_curated_seed=True)
    print(f"Harvest finished. New added: {created}. Total in catalog: {total}.")
