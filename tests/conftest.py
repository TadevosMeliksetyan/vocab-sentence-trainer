
from fastapi.testclient import TestClient
from api import app, get_vocab
import pytest

class FakeVocab:
    def __init__(self):
        self.data = {"deviate": {"definition": "to depart", "unknown_count": 0}}
        self.fail_gemini = False

    def get(self, word):
        return self.data.get(word)

    def define(self, word):
        if self.fail_gemini:
            raise RuntimeError("Gemini is down")
        return f"fake definition of {word}"

    def add_word(self, word, definition=None):
        ...


    # ... add_word, pick_review, make_sentence, mark_unknown (նախորդ օրինակից)


@pytest.fixture
def fake_vocab():
    return FakeVocab()


@pytest.fixture
def client(fake_vocab):
    app.dependency_overrides[get_vocab] = lambda: fake_vocab
    yield TestClient(app)
    app.dependency_overrides.clear()