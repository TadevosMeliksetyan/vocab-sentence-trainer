"""Core logic: word storage, embeddings, word selection, Gemini calls.

No input() / print() here, so the same code can be used by a web UI (app.py)
or by a notebook.
"""
import json
import os
from pydantic import BaseModel
from dotenv import load_dotenv
from storage import WordStore

import numpy as np
load_dotenv()

DATA_FILE = "words.db"          # {"word": {"definition": "...", "unknown_count": 0}}
LLM_MODEL = os.environ["GEMINI_MODEL"]
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DB_FILE = os.getenv("DB_PATH", "words.db")
RULES = """You help me learn English vocabulary.

You get JSON with "new_word" (one word/phrase with its definition) and
"review_words" (other words with definitions, for review).
Write ONE natural English sentence.

Priority:
1. The sentence is mainly about the new word. Use it in the meaning given by its
   definition, in a concrete everyday situation (a person doing something), so a learner
   can guess its meaning from context. Do not copy the definition.
2. Also use the review words, but only as supporting parts. If a review word would make
   the sentence unnatural or unclear, skip it. Never sacrifice the new word's clarity.

Other rules:
- Keep each used word in its given form (only verb tense may change).
- Use an idiom only where a native speaker would really say it.
- Everyday, correct English, one sentence, not too long.
- Output only the sentence."""


class Vocab:
    def __init__(self, path=DATA_FILE):
        # heavy imports live here, so `import vocab` stays fast
        from google import genai
        from sentence_transformers import SentenceTransformer

        key = os.environ.get("GEMINI_API_KEY")
        if not key:
            raise RuntimeError("Set the GEMINI_API_KEY environment variable first.")
        self.client = genai.Client()
        self.st = SentenceTransformer(EMBED_MODEL, device='cpu')
        self.path = path
        if not os.path.exists(path):
            print(f"WARNING: {os.path.abspath(path)} not found, starting with an empty word list.")
        self.store = WordStore(path)       
        self.data = self.store.all()       
        self.rebuild()

    def get(self, word):
        return self.store.get(word)

    # ---- the single source of truth is self.data; words and vecs are derived from it
    def rebuild(self):
        self.words = list(self.data)
        texts = [f"{w}: {self.data[w]['definition']}" for w in self.words]
        self.vecs = self.st.encode(texts, normalize_embeddings=True)


    # ---- Gemini calls
    def _ask(self, prompt, system=None):
        from google.genai import types

        config = types.GenerateContentConfig(system_instruction=system) if system else None
        r = self.client.models.generate_content(model=LLM_MODEL, contents=prompt, config=config)
        return (r.text or "").strip()
    
  
    def define(self, word):
        return self._ask(f'Give a short, simple definition (max 15 words) of "{word}" '
                         "in its most common meaning. Output only the definition.")

    def make_sentence(self, word, review):
        payload = {
            "new_word": {word: self.data[word]["definition"]},
            "review_words": {w: self.data[w]["definition"] for w in review},
        }
        return self._ask(json.dumps(payload, ensure_ascii=False), system=RULES)

    # ---- word storage
    def add_word(self, word, definition):
        """Add a word, or update its definition (keeps unknown_count)."""
        old = self.data.get(word, {})
        self.data[word] = {"definition": definition,
                           "unknown_count": old.get("unknown_count", 0)}
        self.store.upsert(word, definition)
        self.data = self.store.all()
        self.rebuild()

    def mark_unknown(self, words):
        self.store.increment_unknown(words)
        for w in words:
            self.data[w]["unknown_count"] += 1


    # ---- selection
    def pick_review(self, word, k=2, skip=3, pool=30):
        """Pick k review words related to `word`.

        - rank all other words by similarity to `word`
        - skip the `skip` closest ones (they are often near-synonyms -> bad sentences)
        - from the next `pool` words, pick k at random, where a word is more likely to be
          picked the more often I marked it as unknown (weight = 1 + unknown_count)
        """
        i = self.words.index(word)
        scores = self.vecs @ self.vecs[i]
        scores[i] = -np.inf                              # never pick the word itself
        order = np.argsort(-scores)[skip:skip + pool]
        order = order[np.isfinite(scores[order])]
        if len(order) == 0:
            return []
        weights = np.array([1 + self.data[self.words[j]]["unknown_count"] for j in order],
                           dtype=float)
        chosen = np.random.choice(order, size=min(k, len(order)), replace=False,
                                  p=weights / weights.sum())
        return [self.words[j] for j in chosen]