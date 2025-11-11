import os
import time
from typing import Dict, Optional, Any, List

import requests
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type


class OMDbError(Exception):
    pass


class OMDbClient:
    BASE_URL = "https://www.omdbapi.com/"

    def __init__(self, api_key: Optional[str] = None, timeout_seconds: int = 12) -> None:
        self.api_key = api_key or os.getenv("OMDB_API_KEY")
        self.timeout_seconds = timeout_seconds

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key)

    def _params(self, extra: Dict[str, Any]) -> Dict[str, Any]:
        if not self.is_configured:
            raise OMDbError("OMDb API key not configured.")
        params = {"apikey": self.api_key, **extra}
        return params

    @retry(
        reraise=True,
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=8),
        retry=retry_if_exception_type((requests.RequestException, OMDbError)),
    )
    def _get(self, params: Dict[str, Any]) -> Dict[str, Any]:
        resp = requests.get(self.BASE_URL, params=params, timeout=self.timeout_seconds)
        if resp.status_code != 200:
            raise OMDbError(f"OMDb HTTP {resp.status_code}: {resp.text[:200]}")
        data = resp.json()
        if not data or data.get("Response") == "False":
            raise OMDbError(data.get("Error", "Unknown OMDb error"))
        return data

    def search(self, query: str, page: int = 1, media_type: str = "movie") -> Dict[str, Any]:
        return self._get(self._params({"s": query, "type": media_type, "page": page}))

    def get_by_id(self, imdb_id: str) -> Dict[str, Any]:
        return self._get(self._params({"i": imdb_id, "plot": "short"}))

    def get_by_title(self, title: str, year: Optional[int] = None) -> Dict[str, Any]:
        params: Dict[str, Any] = {"t": title, "plot": "short"}
        if year:
            params["y"] = year
        return self._get(self._params(params))

    def harvest_catalog(
        self,
        pages_per_token: int = 5,
        tokens: Optional[List[str]] = None,
        seed_titles: Optional[List[str]] = None,
        year_range: Optional[List[int]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Heuristic catalog builder:
        - Searches OMDb by common tokens (many pages) to discover imdbIDs
        - Optionally hydrates a curated list of seed_titles directly by title
        - Optional year_range as [start, end] for targeted title fetches
        Returns list of detailed movie dicts.
        """
        if tokens is None:
            tokens = ["the", "love", "man", "woman", "war", "day", "night", "life", "death", "story", "dark", "light"]
        seen_ids: set[str] = set()
        movies: List[Dict[str, Any]] = []
        # Seed by tokens (broad discovery)
        for token in tokens:
            for page in range(1, max(1, int(pages_per_token)) + 1):
                try:
                    time.sleep(0.15)  # be polite
                    res = self.search(token, page=page, media_type="movie")
                except Exception:
                    break
                for item in res.get("Search", []):
                    imdb_id = item.get("imdbID")
                    if not imdb_id or imdb_id in seen_ids:
                        continue
                    seen_ids.add(imdb_id)
                    try:
                        time.sleep(0.15)
                        full = self.get_by_id(imdb_id)
                        movies.append(full)
                    except Exception:
                        continue
        # Hydrate curated titles directly
        if seed_titles:
            for title in seed_titles:
                if not title or not title.strip():
                    continue
                try:
                    time.sleep(0.15)
                    if year_range and len(year_range) == 2:
                        # try with year hint; fallback without
                        try:
                            full = self.get_by_title(title.strip(), year=year_range[0])
                        except Exception:
                            full = self.get_by_title(title.strip())
                    else:
                        full = self.get_by_title(title.strip())
                except Exception:
                    continue
                imdb_id = full.get("imdbID")
                if imdb_id and imdb_id not in seen_ids:
                    seen_ids.add(imdb_id)
                    movies.append(full)
        return movies


