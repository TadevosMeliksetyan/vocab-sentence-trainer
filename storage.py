import sqlite3
import json


class WordStore:
    def __init__(self, path="words.db"):
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.execute("""
            CREATE TABLE IF NOT EXISTS words (
                word          TEXT PRIMARY KEY,
                definition    TEXT NOT NULL,
                unknown_count INTEGER NOT NULL DEFAULT 0
            )
        """)
        self.db.commit()

    def get(self, word):
        row = self.db.execute(
            "SELECT definition, unknown_count FROM words WHERE word = ?", (word,)
        ).fetchone()
        if row is None:
            return None
        return {"definition": row[0], "unknown_count": row[1]}


    def upsert(self, word, definition):
        self.db.execute(
            """
            INSERT INTO words (word, definition) VALUES (?, ?)
            ON CONFLICT(word) DO UPDATE SET definition = excluded.definition
            """,
            (word, definition),
        )
        self.db.commit()


    def increment_unknown(self, words):
        for w in words:
            self.db.execute(
                "UPDATE words SET unknown_count = unknown_count + 1 WHERE word = ?",
                (w,),
            )
        self.db.commit()
        
    
    def all(self):
        rows = self.db.execute(
            "SELECT word, definition, unknown_count FROM words",
        ).fetchall()
        data = {}
        for row in rows:
            data[row[0]] = {"definition": row[1], "unknown_count": row[2]}
        return data

    def set_unknown_counts(self, word, count):
        rows = self.db.execute(
            "UPDATE words SET (unknown_count) = ? WHERE word = ?",
             (count, word)
        )
        self.db.commit()

    def close(self):
        self.db.close()
        