# memory/retrieval_walk.py

from memory.memory_store_db import load_all_memory, touch_memory, cosine_sim, embed
import heapq
import math

def compute_dynamic_depth(query, recent_context="", base_depth=1, max_cap=5):
    """
    calculate retrieval walk depth based on:
      - query length (longer → deeper)
      - semantic richness of recent context (more unique content → deeper)
    """
    words = len(query.split())
    query_factor = math.log1p(words)

    context_words = recent_context.split()
    unique_ratio = len(set(context_words)) / len(context_words) if context_words else 0.5

    depth = base_depth + int(query_factor * (1 + unique_ratio))
    return min(depth, max_cap)

def retrieval_walk(query, recent_context="", top_k=5, similarity_threshold=0.15, base_depth=1, max_cap=5):
    """
    retrieve relevant memories with a context-aware dynamic depth walk
    """
    q_vec = embed(query)
    all_mems = load_all_memory()
    
    max_depth = compute_dynamic_depth(query, recent_context, base_depth, max_cap)
    
    pq = []  # (score, depth, mem_id, mem_data)
    for mem in all_mems:
        mem_id, text, emb, *rest = mem
        score = cosine_sim(q_vec, emb)
        if score >= similarity_threshold:
            heapq.heappush(pq, (-score, 0, mem_id, mem))

    visited = set()
    results = []

    while pq and len(results) < top_k:
        neg_score, depth, mem_id, mem_data = heapq.heappop(pq)
        if mem_id in visited or depth > max_depth:
            continue

        visited.add(mem_id)
        results.append({
            "id": mem_id,
            "text": mem_data[1],
            "score": -neg_score,
            "depth": depth
        })

        next_depth = depth + 1
        if next_depth > max_depth:
            continue

        # associative walk
        for other_mem in all_mems:
            other_id, other_text, other_emb, *rest = other_mem
            if other_id in visited:
                continue
            assoc_score = cosine_sim(mem_data[2], other_emb)
            if assoc_score >= similarity_threshold:
                heapq.heappush(pq, (-assoc_score, next_depth, other_id, other_mem))

        touch_memory(mem_id)

    return results