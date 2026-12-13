"""Core logic: word storage, embeddings, word selection, Gemini calls.

No input() / print() here, so the same code can be used by a web UI (app.py)
or by a notebook.
"""
import json
import os
from dotenv import load_dotenv
from storage import WordStore
import gamma 
import numpy as np
from pathlib import Path
load_dotenv()


LLM_MODEL = os.environ["GEMINI_MODEL"]
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DB_FILE = os.getenv("DB_PATH", str(Path(__file__).parent / "data" / "words.db"))
RULES = """You help me learn English vocabulary.
Input JSON: "new_word" (word/phrase + definition) and "review_words" (words + definitions).

Write ONE short, natural English sentence: under 20 words, ideally 10-15.

1. Focus on the new word. Use it in its given meaning, in a concrete everyday
   situation, so its meaning is clear from context. Don't copy the definition.
2. Use both review words if they fit naturally. If one makes the sentence long,
   unnatural or unclear, drop it. The new word always comes first.
3. Keep each word in its given form (only verb tense may change).
4. Use idioms only as a native speaker would.

Output only the sentence."""


class Vocab:
    def __init__(self, path=DB_FILE):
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

    
    def rebuild(self):
        self.words, self.vecs = self.store.vectors() 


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


    def give_embed(self, word, definition):
        word_def = f"{word}: {definition}"
        embed = self.st.encode(word_def, normalize_embeddings=True).astype(np.float32)
        return embed

    # ---- word storage
    def add_word(self, word, definition=None):
        """Add a word, or update its definition and gives posterior."""
        old = self.data.get(word, {})
        if old and not definition:
            self.mark_unknown([word])                        
            self.change_params([word], remember=False)       
            self.data = self.store.all()
        elif not old and definition:
            embedding = self.give_embed(word, definition = definition)
            blob = embedding.tobytes()
            alpha, beta = gamma.prior_from_halflife()
            unknown_count = 0
            self.store.upsert(word, definition, blob, unknown_count, alpha, beta)
            self.data = self.store.all()
            self.rebuild()


    def mark_unknown(self, words):
        self.store.increment_unknown(words)
        for w in words:
            self.data[w]["unknown_count"] += 1


    def change_params(self, words, remember=None): #remember = True/False
        for word in words:
            self.store.set_params(word, 
                *gamma.give_posterior(*self.store.give_params(word), remember=remember))


    def record_review(self, reviewed, unknown):
        self.mark_unknown(unknown)
        remembered = set(reviewed) - set(unknown)
        self.change_params(remembered, remember=True)
        self.change_params(unknown, remember=False)
        self.data = self.store.all()


    # ---- selection
    def pick_review(self, word, k=3, skip=3, pool=30):
        """Pick k review words related to `word`.

        - rank all other words by similarity to `word`
        - skip the `skip` closest ones (they are often near-synonyms -> bad sentences)
        - from the next `pool` words, pick k at random, where a word is more likely to be
        picked the more likely I am to have forgotten it (weight = 1 - recall).
        """
        i = self.words.index(word)
        scores = self.vecs @ self.vecs[i]
        scores[i] = -np.inf                              # never pick the word itself
        order = np.argsort(-scores)[skip:skip + pool]
        order = order[np.isfinite(scores[order])]
        if len(order) == 0:
            return []
       
        weights = []
        for i in order:
            weight = gamma.recall_now(*self.store.give_params(self.words[i]))
            weights.append(1-weight)
        weights = np.array(weights)
        p = weights / weights.sum()
        chosen = np.random.choice(order, size=min(k, len(order)), replace=False,
                                  p=p)
        return [self.words[j] for j in chosen]