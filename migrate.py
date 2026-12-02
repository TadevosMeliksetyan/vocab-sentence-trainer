import json
from storage import WordStore
from pathlib import Path




with open("words.json", encoding="utf-8") as f:

    data = json.load(f)

store = WordStore("words.db")
for word, info in data.items():
    store.upsert(word, info["definition"])
    store.set_unknown_counts(word, info["unknown_count"])
    # ← ինչպես պահպանել նաև info["unknown_count"]-ը? մտածիր
print(f"Migrated {len(store.all())} words")


