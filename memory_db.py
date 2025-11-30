# memory_db.py
import sqlite3
import pickle

conn = sqlite3.connect("memory.db")
cur = conn.cursor()

cur.execute("""
CREATE TABLE IF NOT EXISTS memory (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  text TEXT NOT NULL,
  embedding BLOB NOT NULL
)
""")
conn.commit()

def save_memory(text, embedding):
    cur.execute("INSERT INTO memory (text, embedding) VALUES (?, ?)",
                (text, pickle.dumps(embedding)))
    conn.commit()

def load_all_memory():
    cur.execute("SELECT text, embedding FROM memory")
    rows = cur.fetchall()
    return [(text, pickle.loads(emb)) for text, emb in rows]