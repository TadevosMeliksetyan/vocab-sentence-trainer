import sqlite3
import numpy as np

class WordStore:
    def __init__(self, path="words.db"):
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.execute("""
            CREATE TABLE IF NOT EXISTS words (
                word          TEXT PRIMARY KEY,
                definition    TEXT NOT NULL,
                embedding     BLOB,   
                unknown_count INTEGER NOT NULL DEFAULT 0,
                alpha REAL NOT NULL,
                beta REAL NOT NULL,
                last_review  TEXT NOT NULL
            )
        """)
        self.db.commit()


    def get(self, word):
        row = self.db.execute(
            "SELECT definition FROM words WHERE word = ?", (word,)
        ).fetchone()
        if row is None:
            return None
        return {"definition": row[0]}


    def upsert(self, word, definition, embedding, unknown_count, alpha, beta):
        self.db.execute(
            """
            INSERT INTO words (word, definition, embedding, unknown_count, alpha, beta, last_review) 
            VALUES (?, ?, ?, ?, ?, ?, datetime('now'))
            ON CONFLICT(word) DO UPDATE SET definition = excluded.definition,
            embedding = COALESCE(excluded.embedding, words.embedding), unknown_count = excluded.unknown_count, 
            alpha = excluded.alpha, beta = excluded.beta, last_review = datetime('now')
            """,
            (word, definition, embedding, unknown_count, alpha, beta),
        )
        self.db.commit()


    def increment_unknown(self, words):
        for w in words:
            self.db.execute(
                "UPDATE words SET unknown_count = unknown_count + 1 WHERE word = ?",
                (w,),
            )
        self.db.commit()
        

    def set_params(self, word, alpha, beta):
    
        self.db.execute(
            """UPDATE words
            SET alpha = ?, beta = ?, last_review = datetime('now')
            WHERE word = ?""",
            (alpha, beta, word)
        )
        self.db.commit()

    
    def all(self):
        rows = self.db.execute(
            "SELECT word, definition, unknown_count, alpha, beta, last_review FROM words",
        ).fetchall()
        data = {}
        for row in rows:
            data[row[0]] = {"definition": row[1], "unknown_count": row[2],
                             "alpha": row[3], "beta": row[4], "last_review": row[5]}
        return data


    def set_unknown_counts(self, word, unknown_count):
        rows = self.db.execute(
            "INSERT INTO words (unknown_count) = ? WHERE word = ?",
            (unknown_count, word) 
        )
        self.db.commit()


    def give_params(self, word):
        row = self.db.execute(
            """SELECT alpha, beta, 
            julianday('now') - julianday(last_review) as t_days
            FROM words WHERE word = ?""", (word,)
            ).fetchone()
        if row is None:
            return None
        # If the same word is looked up again soon after the last review
        # (e.g. within a few hours), delta is close to 0 (not exactly 0:
        # julianday gives fractions of a day). A tiny delta makes
        # p = (beta / (beta + delta)) ** alpha almost 1, so the "forgot"
        # update divides by (1 - p) ≈ 0 and blows up. We therefore use a
        # minimum delta of 0.5 days: forgetting a word within hours means
        # it is hard, and 0.5 is a reasonable middle value.
        t_days = max(row[2], 0.5)
        return row[0], row[1], t_days


    def vectors(self):
        rows = self.db.execute("SELECT word, embedding FROM words WHERE embedding IS NOT NULL").fetchall()
        if not rows:
            return [], np.empty((0, 384), dtype=np.float32)
        words = [r[0] for r in rows]
        vecs = np.stack([np.frombuffer(r[1], dtype=np.float32) for r in rows])
        return words, vecs

    
    def close(self):
        self.db.close()
        