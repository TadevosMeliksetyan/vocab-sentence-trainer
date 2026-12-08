import json
from storage import WordStore
from pathlib import Path
import gamma



with open("words.json", encoding="utf-8") as f:

    data = json.load(f)

store = WordStore("words.db")
for word, info in data.items():
    store.upsert(word, info['definition'], info['unknown_count'], *gamma.prior_from_halflife() )
   

print(f"Migrated {len(store.all())} words")
 

