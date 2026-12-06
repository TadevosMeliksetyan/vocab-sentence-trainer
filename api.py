from vocab import Vocab
from fastapi import FastAPI, HTTPException, Depends, Request   
from contextlib import asynccontextmanager
from pydantic import BaseModel
import json

@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.vocab = Vocab()
    yield
    app.state.vocab.store.db.close()

app = FastAPI(lifespan=lifespan)
                                                     
def get_vocab(request: Request) -> Vocab:
    return request.app.state.vocab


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
def make_sentence(res : SentenceRequest, vocab: Vocab = Depends(get_vocab)):
    word, definition = res.word, res.definition
    if not res.word or not res.definition:
        raise HTTPException(status_code=400, detail="Need a word and a definition.")
    try:
        vocab.add_word(word, definition)
        reviews = vocab.pick_review(word)
        sentence = vocab.make_sentence(word, reviews)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Gemini error: {e}")
    return SentenceResponse(word=word, sentence=sentence, review_words=reviews)


@app.post("/unknown")
def save_unknown(res: ResponseUnknown, vocab: Vocab = Depends(get_vocab)):
    vocab.mark_unknown(res.unknown)


# if __name__ == "__main__":
#     print('not crushed yay!')