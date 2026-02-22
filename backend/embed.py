import os
import pandas as pd # type: ignore
import numpy as np # type: ignore
import faiss # type: ignore
from sentence_transformers import SentenceTransformer # type: ignore

DATA_PATH = "data"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

def load_all_songs():
    all_files = [f for f in os.listdir(DATA_PATH) if f.endswith(".csv")]
    dfs = []

    for file in all_files:
        file_path = os.path.join(DATA_PATH, file)
        df = pd.read_csv(file_path)
        dfs.append(df)

    combined_df = pd.concat(dfs, ignore_index=True)
    combined_df = combined_df[["Artist", "Title", "Album", "Lyric"]]
    combined_df = combined_df.dropna(subset=["Lyric"])

    return combined_df


def generate_embeddings(df):
    print("Loading embedding model...")
    model = SentenceTransformer(EMBEDDING_MODEL)

    print("Generating embeddings for lyrics...")
    embeddings = model.encode(
        df["Lyric"].tolist(),
        show_progress_bar=True,
        convert_to_numpy=True
    )

    return embeddings


def create_faiss_index(embeddings):
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)
    return index


if __name__ == "__main__":
    print("Loading songs...")
    df = load_all_songs()

    embeddings = generate_embeddings(df)

    print("Creating FAISS index...")
    index = create_faiss_index(embeddings)

    print("Saving files...")
    np.save("embeddings.npy", embeddings)
    faiss.write_index(index, "songs_index.faiss")
    df.to_csv("songs_metadata.csv", index=False)

    print("All done. Embeddings and index saved.")