from sentence_transformers import SentenceTransformer
import numpy as np

# load once, shared across program
model = SentenceTransformer("all-MiniLM-L6-v2")

def embed(text):
    # returns a numpy vector
    return model.encode([text])[0]

def cosine_sim(v1, v2):
    # standard cosine similarity
    denom = (np.linalg.norm(v1) * np.linalg.norm(v2))
    if denom == 0:
        return 0.0
    return float(np.dot(v1, v2) / denom)