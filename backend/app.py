import numpy as np # type: ignore
import pandas as pd # type: ignore
import faiss # type: ignore
import requests # type: ignore
from fastapi import FastAPI # type: ignore
from pydantic import BaseModel # type: ignore
from sentence_transformers import SentenceTransformer # type: ignore

# Load model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Load metadata
metadata = pd.read_csv("songs_metadata.csv")

# Load embeddings
embeddings = np.load("embeddings.npy")

# Normalize embeddings for cosine similarity
faiss.normalize_L2(embeddings)

# Create cosine similarity index
dimension = embeddings.shape[1]
index = faiss.IndexFlatIP(dimension)
index.add(embeddings)

app = FastAPI()

class UserInput(BaseModel):
    text: str

def get_itunes_data(artist, title):
    query = f"{artist} {title}"
    url = "https://itunes.apple.com/search"
    
    params = {
        "term": query,
        "media": "music",
        "limit": 5
    }

    try:
        response = requests.get(url, params=params)
        data = response.json()

        if data["resultCount"] > 0:
            for result in data["results"]:
                track_name = result.get("trackName", "").lower()
                artist_name = result.get("artistName", "").lower()

                if (
                    title.lower() in track_name
                    and artist.lower() in artist_name
                ):
                    return {
                        "album_cover": result.get("artworkUrl100"),
                        "apple_music_url": result.get("trackViewUrl")
                    }

            # fallback to first result if no close match
            result = data["results"][0]
            return {
                "album_cover": result.get("artworkUrl100"),
                "apple_music_url": result.get("trackViewUrl")
            }

    except:
        pass

    return {
        "album_cover": None,
        "apple_music_url": None
    }

@app.post("/search")
def search_songs(user_input: UserInput):
    query_embedding = model.encode(
        [user_input.text],
        convert_to_numpy=True
    )

    faiss.normalize_L2(query_embedding)

    similarities, indices = index.search(query_embedding, 5)

    results = []

    for i, idx in enumerate(indices[0]):
        song = metadata.iloc[int(idx)]
        similarity_percent = float(similarities[0][i]) * 100

        itunes_data = get_itunes_data(song["Artist"], song["Title"])

        youtube_link = f"https://www.youtube.com/results?search_query={song['Artist']}+{song['Title']}"

        results.append({
            "artist": str(song["Artist"]),
            "title": str(song["Title"]),
            "album": str(song["Album"]),
            "similarity_percent": round(similarity_percent, 2),
            "album_cover": itunes_data["album_cover"],
            "apple_music_url": itunes_data["apple_music_url"],
            "youtube_search_url": youtube_link
        })

    return {"results": results}