import json
import os
from .embeddings import embed, cosine_sim

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "memories.json")

def load_memories():
    if not os.path.exists(DATA_PATH):
        # We should just create the file if none exists.
        return []
    # This just reads the file under the utf-8 encoding, before returning as a json result
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        return json.load(f)

def save_memories(memories):
    # Opens file before proceeding to dump all memories into the json file
    with open(DATA_PATH, "w", encoding="utf-8") as f:
        json.dump(memories, f, indent=2, ensure_ascii=False)

def add_memory(text):
    # load the memories, before adding a new id, then appending the memories with the relevant text from the embedding
    memories = load_memories()
    new_id = (max([m["id"] for m in memories]) + 1) if memories else 1
    memories.append({
        "id": new_id,
        "text": text
    })
    save_memories(memories)
    return new_id

def search_memories(query):
    memories = load_memories()
    # embed the query
    q_vec = embed(query)

    scored = []
    # for each memory, compute the cosine similarity with the query
    for m in memories:
        m_vec = embed(m["text"])
        score = cosine_sim(q_vec, m_vec)
        scored.append((score, m))

    # sort the scored list by score, and return the top results
    scored.sort(reverse=True, key=lambda x: x[0])
    # return the top results
    return [m for score, m in scored if score > 0.15]  # threshold to ignore noise