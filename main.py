from memory.memory_store_db import init_db, add_memory, search_memories, load_all_memory

chat_history = []

def query_interpreter(query):
    """
    Decides retrieval strategy based on query.
    Returns a dict with depth and threshold parameters.
    """
    lowered = query.lower()
    # shallow: default semantic search
    params = {"depth": 0, "threshold": 0.15, "force_all": False}

    # full retrieval trigger
    if any(k in lowered for k in ["all memories", "show everything", "check memories"]):
        params["force_all"] = True
        params["threshold"] = 0.0  # get everything
        params["depth"] = 2  # max depth

    # deeper search triggers (abstract/general queries)
    elif any(k in lowered for k in ["tell me", "explain", "describe", "ideas"]):
        params["depth"] = 1
        params["threshold"] = 0.1

    return params

def dynamic_search(query):
    params = query_interpreter(query)

    if params["force_all"]:
        # bypass threshold, get all memories
        mems = load_all_memory()
        results = [{"text": m[1], "id": m[0], "score": 1.0, "depth": 2} for m in mems]
    else:
        # normal search with adjusted threshold
        results = search_memories(query, top_k=20, score_threshold=params["threshold"])
        # annotate with depth
        for r in results:
            r["depth"] = params["depth"]

    return results

def chat():
    while True:
        user_input = input("you: ").strip()
        if user_input.lower() == "exit":
            break

        chat_history.append(user_input)
        results = dynamic_search(user_input)

        print("\nretrieved memories:")
        if not results:
            print("(none)")
        else:
            for r in results:
                print(f"- [depth {r.get('depth', 0)}] {r['text']} (score: {r.get('score', 0):.3f})")
        print("\n")

        # optionally store the input
        add_memory(user_input)

# init DB if needed
init_db()
chat()