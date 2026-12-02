from api import app, get_vocab
from storage import WordStore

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
    r = client.post("/definition", json={})         
    assert r.status_code == 422


from storage import WordStore


def make_store(tmp_path):
    return WordStore(tmp_path / "test.db")       


def test_get_missing_word_returns_none(tmp_path):
    store = make_store(tmp_path)
    assert store.get("zzz") is None


def test_upsert_then_get(tmp_path):
    store = make_store(tmp_path)
    store.upsert("deviate", "to depart")
    assert store.get("deviate") == {"definition": "to depart", "unknown_count": 0}


def test_upsert_keeps_unknown_count(tmp_path):
    store = make_store(tmp_path)
    store.upsert("deviate", "old definition")
    store.increment_unknown(["deviate"])
    store.upsert("deviate", "new definition")

    info = store.get("deviate")
    assert info["definition"] == "new definition"
    assert info["unknown_count"] == 1


def test_increment_unknown_several_words(tmp_path):
    store = make_store(tmp_path)
    store.upsert("deviate", "to depart")
    store.upsert("ponder", "to think")
    store.increment_unknown(["deviate", "ponder"])
    store.increment_unknown(["ponder"])

    assert store.get("deviate")["unknown_count"] == 1
    assert store.get("ponder")["unknown_count"] == 2


def test_all_returns_every_word(tmp_path):
    store = make_store(tmp_path)
    store.upsert("deviate", "to depart")
    store.upsert("ponder", "to think")

    words = store.all()
    assert len(words) == 2
    assert words["ponder"]["definition"] == "to think"


def test_all_on_empty_db_returns_empty_dict(tmp_path):
    store = make_store(tmp_path)
    assert store.all() == {}



def test_set_unknown_count_sets_exact_value(tmp_path):
    store = make_store(tmp_path)
    store.upsert("ponder", "to think")
    store.set_unknown_counts("ponder", 5)
    assert store.get("ponder")['unknown_count'] == 5
