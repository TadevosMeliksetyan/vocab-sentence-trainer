"""One-off: add the embedding column and fill it for existing words. Safe to rerun."""
import numpy as np
from sentence_transformers import SentenceTransformer
from storage import WordStore
from vocab import DB_FILE, EMBED_MODEL

store = WordStore(DB_FILE)
cols = [r[1] for r in store.db.execute("PRAGMA table_info(words)")]
if "embedding" not in cols:
    store.db.execute("ALTER TABLE words ADD COLUMN embedding BLOB")

rows = store.db.execute(
    "SELECT word, definition FROM words WHERE embedding IS NULL").fetchall()
if rows:
    st = SentenceTransformer(EMBED_MODEL, device="cpu")
    texts = [f"{w}: {d}" for w, d in rows]          
    vecs = st.encode(texts, normalize_embeddings=True).astype(np.float32)
    for (word, _), vec in zip(rows, vecs):
        store.db.execute("UPDATE words SET embedding = ? WHERE word = ?",
                         (vec.tobytes(), word))
store.db.commit()
print(f"filled {len(rows)} embeddings")
store.close()