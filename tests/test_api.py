from fastapi.testclient import TestClient
from api import app, get_vocab


def test_existing_word(client):
    r = client.get("/words/deviate")
    assert r.status_code == 200
    assert r.json()["definition"] == "to depart"


def test_missing_word_returns_404(client):
    r = client.get("/words/zzz")
    assert r.status_code == 404


def test_definition_returns_fake(client):
    r = client.post("/definition", json={"word": "ponder"})
    assert r.status_code == 200
    assert r.json()["definition"] == "fake definition of ponder"


def test_definition_missing_word_returns_422(client):
    r = client.post("/definition", json={})          # body-ում word չկա
    assert r.status_code == 422