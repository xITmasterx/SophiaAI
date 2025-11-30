# memory_store_db.py
import sqlite3
import pickle
import os
import time
from datetime import datetime, timezone
from .embeddings import embed, cosine_sim

DB_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "memory.db")

def get_conn():
    return sqlite3.connect(DB_PATH)

def _now_iso():
    return datetime.now(timezone.utc).isoformat()

def init_db():
    """
    create table if not exists for new installs.
    for existing DBs run migrate_db() once after init_db()
    """
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("""
    CREATE TABLE IF NOT EXISTS memory (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      text TEXT NOT NULL,
      embedding BLOB NOT NULL,
      created_at TEXT DEFAULT (CURRENT_TIMESTAMP),
      last_accessed TEXT DEFAULT (CURRENT_TIMESTAMP),
      access_count INTEGER DEFAULT 0,
      source TEXT DEFAULT 'user',
      importance REAL DEFAULT 0.0
    )
    """)
    conn.commit()
    conn.close()

def migrate_db():
    """
    safe migration for older DBs:
      - adds created_at and last_accessed (no non-constant default in ALTER)
      - sets reasonable defaults for existing rows
      - adds access_count/source/importance (constant defaults OK)
    call this one-time after you replace the module.
    """
    conn = get_conn()
    cur = conn.cursor()

    # gather existing columns
    cur.execute("PRAGMA table_info(memory)")
    cols = {row[1] for row in cur.fetchall()}  # set of column names

    # add timestamp columns without non-constant defaults
    if "created_at" not in cols:
        cur.execute("ALTER TABLE memory ADD COLUMN created_at TEXT")
    if "last_accessed" not in cols:
        cur.execute("ALTER TABLE memory ADD COLUMN last_accessed TEXT")

    # add other columns (constants are fine in ALTER)
    if "access_count" not in cols:
        cur.execute("ALTER TABLE memory ADD COLUMN access_count INTEGER DEFAULT 0")
    if "source" not in cols:
        cur.execute("ALTER TABLE memory ADD COLUMN source TEXT DEFAULT 'user'")
    if "importance" not in cols:
        cur.execute("ALTER TABLE memory ADD COLUMN importance REAL DEFAULT 0.0")

    # populate timestamp columns for existing rows
    cur.execute("""
      UPDATE memory
      SET created_at = COALESCE(created_at, datetime('now')),
          last_accessed = COALESCE(last_accessed, datetime('now'))
      WHERE rowid IS NOT NULL
    """)

    conn.commit()
    conn.close()

def add_memory(text, source="user", importance=0.0):
    """
    embed text, store with metadata. returns inserted row id.
    """
    vec = embed(text)
    created_at = _now_iso()
    last_accessed = created_at
    conn = get_conn()
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO memory (text, embedding, created_at, last_accessed, access_count, source, importance)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (text, pickle.dumps(vec), created_at, last_accessed, 0, source, float(importance))
    )
    conn.commit()
    rowid = cur.lastrowid
    conn.close()
    return rowid

def touch_memory(mem_id):
    """
    bump last_accessed and access_count — call when a memory is used/chosen.
    """
    now = _now_iso()
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("""
        UPDATE memory
        SET last_accessed = ?, access_count = COALESCE(access_count, 0) + 1
        WHERE id = ?
    """, (now, mem_id))
    conn.commit()
    conn.close()

def _parse_iso_or_fallback(iso_str, fallback_ts):
    if not iso_str:
        return fallback_ts
    try:
        # sqlite isoformat stored by us uses timezone=z, but fromisoformat handles it
        dt = datetime.fromisoformat(iso_str)
        return dt.timestamp()
    except Exception:
        return fallback_ts

def search_memories(query, top_k=10, score_threshold=0.12):
    """
    semantic search:
      - embed the query
      - compute cosine similarity with each memory
      - apply a small recency bias (older -> slightly lower)
      - return top results as list of dicts with metadata
    """
    q_vec = embed(query)
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("SELECT id, text, embedding, created_at, last_accessed, access_count, source, importance, rowid FROM memory")
    rows = cur.fetchall()
    conn.close()

    scored = []
    now_ts = datetime.now(timezone.utc).timestamp()

    for _id, text, emb_blob, created_at, last_accessed, access_count, source, importance, rowid in rows:
        try:
            m_vec = pickle.loads(emb_blob)
        except Exception:
            continue
        sim = cosine_sim(q_vec, m_vec)

        # compute age in seconds from created_at if available, fallback to rowid/time
        created_ts = _parse_iso_or_fallback(created_at, time.time() if rowid is None else float(rowid))
        age_seconds = max(0.0, now_ts - created_ts)

        # recency bias tuned similarly to your old code
        age_bias = 1 / (1 + (age_seconds / 200000))

        # incorporate importance lightly (0..1 expected). clamp just in case.
        importance_val = float(importance) if importance is not None else 0.0
        importance_val = max(0.0, min(1.0, importance_val))

        # final score: mostly semantic similarity, small push from recency & importance
        score = sim * 0.80 + age_bias * 0.15 + importance_val * 0.05

        scored.append((
            score,
            {
                "id": _id,
                "text": text,
                "score": score,
                "similarity": sim,
                "created_at": created_at,
                "last_accessed": last_accessed,
                "access_count": access_count or 0,
                "source": source,
                "importance": importance_val
            }
        ))

    scored.sort(reverse=True, key=lambda x: x[0])
    results = [m for score, m in scored if score >= score_threshold][:top_k]
    return results

def load_all_memory():
    conn = sqlite3.connect("data/memory.db")
    cur = conn.cursor()
    cur.execute("SELECT * FROM memory")
    rows = cur.fetchall()
    conn.close()
    
    deserialized = []
    for row in rows:
        id_, text, emb_blob, *rest = row
        emb = pickle.loads(emb_blob)
        deserialized.append((id_, text, emb, *rest))
    
    return deserialized
