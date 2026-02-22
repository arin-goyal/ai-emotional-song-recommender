# AI Emotional Song Recommender – V1 (Raw Lyrics Embedding)

## Project Overview
This project is an AI-powered semantic music recommendation system that matches songs to a user's emotional input using vector embeddings and cosine similarity.

The goal is to generate “main character energy” song recommendations based on life situations described by the user.

---

## System Architecture (V1)

User Input  
→ SentenceTransformer Embedding  
→ FAISS Vector Search  
→ Cosine Similarity Ranking  
→ Top 5 Songs Returned  
→ iTunes Metadata Enrichment  

---

## Dataset

- 21 CSV files
- ~5981 songs after initial merge
- Fields:
  - artist
  - title
  - album
  - lyric

---

## Embedding Model

- Model: all-MiniLM-L6-v2
- Embedding dimension: 384
- Similarity metric: Cosine similarity
- Vector database: FAISS (IndexFlatIP)

---

## Backend Stack

- FastAPI
- FAISS
- SentenceTransformers
- Pandas
- NumPy

---

## Features Implemented

- Semantic search using embeddings
- Cosine similarity ranking
- Top 5 song recommendation
- Apple Music metadata via iTunes API
- YouTube search link generation

---

## Known Issues (V1)

### Dataset Problems
- Presence of snippet / incomplete lyrics
- Fan-made or unofficial versions
- Noisy song titles (live, remix, demo)
- Encoding artifacts

### Recommendation Issues
- Full lyrics embedding dilutes emotional signal
- Repetitive chorus affects vector quality
- No structured emotional metadata
- No explicit mood classification

---

## Evaluation (Baseline)

| Query                               | Top Result                         | Manual Rating (1–5) |
|--------------------------------------|------------------------------------|---------------------|
| I feel heartbroken and lonely        | Alone (Ariana Grande Demo)         | 2                   |
| I want to prove everyone wrong       | Speed of Sound (Coldplay)          | 4                   |
| I miss my friend deeply              | Sunburn (Ed Sheeran)               | 3                   |
| I feel unstoppable and confident     | Salem’s Interlude (Khalid)         | 3                   |
| I feel betrayed by my friends        | I’ll See You Soon (Coldplay)       | 3                   |

### Observations

- Average baseline rating: ~3/5
- Semantic similarity works but lacks structured emotional awareness.
- Long lyric embeddings dilute emotional focus.
- Dataset noise affects recommendation quality.

---

## Improvement Plan (V2)

- Dataset cleaning
- Structured emotional extraction using LLM
- Emotion classification layer
- Summary-based embeddings
- Hybrid scoring (semantic + emotional match)
- Improved metadata matching
