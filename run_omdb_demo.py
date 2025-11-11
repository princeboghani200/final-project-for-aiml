from services.omdb_client import OMDbClient, OMDbError

if __name__ == '__main__':
    client = OMDbClient()
    print("OMDb API key configured:", client.is_configured)
    if not client.is_configured:
        print("No OMDb API key found. Set OMDB_API_KEY in the environment or pass it to OMDbClient to run network calls.")
    else:
        try:
            movie = client.get_by_title("The Matrix", year=1999)
            print("Fetched movie:", movie.get("Title"), movie.get("Year"), movie.get("imdbID"))
        except OMDbError as e:
            print("OMDbError:", e)
        except Exception as e:
            print("Unexpected error:", e)
