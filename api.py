from vocab import Vocab
from fastapi import FastAPI, HTTPException, Depends
from pydantic import BaseModel
import json



v = Vocab()
app = FastAPI()

class SentenceRequest(BaseModel):
    word: str
    definition: str

class SentenceResponse(BaseModel):
    word: str
    sentence: str
    review_words: list[str]

class LLM_Definition(BaseModel):
    definition: str

class Definition(BaseModel):
    definition: str
    unknown_count: int
  
class DefineRequest(BaseModel):
    word: str

class ResponseUnknown(BaseModel):
    unknown: list[str]


def get_vocab():
    return v

@app.get("/words/{word}", response_model=Definition)
def get_word(word: str, vocab: Vocab = Depends(get_vocab)):
    info = vocab.get(word)
    if info is None:      # ← առանց սրա None-ի դեպքում կլինի 500
        raise HTTPException(status_code=404, detail="Not in your list")
    return Definition(**info)

@app.post("/definition", response_model=LLM_Definition)
def define(req : DefineRequest, vocab: Vocab = Depends(get_vocab)):
    definition = vocab.define(req.word)
    return LLM_Definition(definition=definition)

@app.post("/sentences", response_model = SentenceResponse)
def make_sentence(res : SentenceRequest):
    word, definition = res.word, res.definition
    if not res.word or not res.definition:
        raise HTTPException(status_code=400, detail="Need a word and a definition.")
    try:
        v.add_word(word, definition)
        reviews = v.pick_review(word)
        sentence = v.make_sentence(word, reviews)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Gemini error: {e}")
    return SentenceResponse(word=word, sentence=sentence, review_words=reviews)


@app.post("/unknown")
def save_unknown(res: ResponseUnknown):
    v.mark_unknown(res.unknown)


# if __name__ == "__main__":
#     print('not crushed yay!')