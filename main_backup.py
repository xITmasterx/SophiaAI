from memory.memory_store_db import init_db, add_memory, search_memories, load_all_memory

chat_history = []

# def build_conversation_context(messages, window=5):
#     recent = messages[-window:]
#     return " ".join(recent)

# def chat():
#     while True:
#         user_input = input("you: ").strip()
#         if user_input.lower() == "exit":
#             break

#         # store it in history
#         chat_history.append(user_input)

#         # build context
#         context_text = build_conversation_context(chat_history)

#         # retrieve memory
#         results = search_memories(context_text)

#         print("retrieved:", results)

#         # optionally, store new memory:
#         add_memory(user_input)

# init_db()
# chat()

mems = load_all_memory()
print(f"total memories: {len(mems)}\n")

for m in mems[:3]:  # first 3 for preview
    id_, text, emb, *rest = m
    print(f"id: {id_}, text: {text}, embedding shape: {emb.shape}")