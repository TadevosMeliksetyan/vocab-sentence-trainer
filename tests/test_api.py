from storage import WordStore
import gamma
from pytest import approx
import numpy as np

# ---- API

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


# ---- WordStore

def make_store(tmp_path):
    return WordStore(str(tmp_path / "test.db"))


def set_days_ago(store, word, days):
    """Pretend the last review was `days` days ago."""
    store.db.execute(
        "UPDATE words SET last_review = datetime('now', ?) WHERE word = ?",
        (f"-{days} days", word),
    )
    store.db.commit()


def test_get_missing_word_returns_none(tmp_path):
    store = make_store(tmp_path)
    assert store.get("zzz") is None


def test_upsert_then_get(tmp_path):
    store = make_store(tmp_path)
    store.upsert("deviate", "to depart", 0, 0, *gamma.prior_from_halflife())
    assert store.get("deviate") == {"definition": "to depart"}


def test_upsert_keeps_unknown_count(tmp_path):
    store = make_store(tmp_path)
    store.upsert("deviate", "old definition", 0, 0, *gamma.prior_from_halflife())
    store.increment_unknown(["deviate"])
    store.upsert("deviate", "new definition", 1, 0, *gamma.prior_from_halflife())

    info = store.get("deviate")
    assert info["definition"] == "new definition"


def test_all_returns_every_word(tmp_path):
    store = make_store(tmp_path)
    store.upsert("deviate", "to depart", 0, 0,  *gamma.prior_from_halflife())
    store.upsert("ponder", "to think", 0, 0, *gamma.prior_from_halflife())

    words = store.all()
    assert len(words) == 2
    assert words["ponder"]["definition"] == "to think"


def test_all_on_empty_db_returns_empty_dict(tmp_path):
    store = make_store(tmp_path)
    assert store.all() == {}


# ---- alpha / beta updates

def test_new_word_gets_prior(tmp_path):
    store = make_store(tmp_path)
    store.upsert("cat", "a pet", 0, 0, *gamma.prior_from_halflife())

    alpha, beta, _ = store.give_params("cat")
    assert alpha == approx(2.0)
    assert beta == approx(2.41)


def test_forgot_updates_alpha_beta(tmp_path):
    store = make_store(tmp_path)
    store.upsert("cat", "a pet", 0, 0, *gamma.prior_from_halflife())
    set_days_ago(store, "cat", 5)

    alpha, beta = gamma.give_posterior(*store.give_params("cat"), remember=False)
    store.upsert("cat", "a pet", 0, 0, alpha, beta)

    new_alpha, new_beta, _ = store.give_params("cat")
    assert new_alpha == approx(2.367, abs=0.01)     # alpha grew
    assert new_beta == approx(2.641, abs=0.01)


def test_remembered_adds_delta_to_beta(tmp_path):
    store = make_store(tmp_path)
    store.upsert("cat", "a pet", 0, 0, *gamma.prior_from_halflife())
    set_days_ago(store, "cat", 5)

    alpha, beta = gamma.give_posterior(*store.give_params("cat"), remember=True)
    assert alpha == approx(2.0)
    assert beta == approx(2.41 + 5, abs=0.01)       # beta <- beta + delta


def test_last_review_is_reset(tmp_path):
    store = make_store(tmp_path)
    store.upsert("cat", "a pet", 0, 0, *gamma.prior_from_halflife())
    set_days_ago(store, "cat", 5)
    store.upsert("cat", "a pet", 0, 0, 2.0, 2.41)

    (days,) = store.db.execute(
        "SELECT julianday('now') - julianday(last_review) FROM words WHERE word = 'cat'"
    ).fetchone()
    assert days < 0.01


def make_vec(seed):
    """Կեղծ embedding. 384 թիվ, ինչպես MiniLM-ինը։"""
    rng = np.random.default_rng(seed)           
    return rng.random(384).astype(np.float32)


def test_vectors_roundtrip(tmp_path):
    """Պահված vector-ը հետ է գալիս նույնը, և ճիշտ բառի հետ։"""
    store = WordStore(tmp_path / "test.db")
    cat, tax = make_vec(1), make_vec(2)
    store.upsert("cat", "a small animal", cat.tobytes(), 0, 2.0, 2.41)
    store.upsert("tax", "money paid to the state", tax.tobytes(), 0, 2.0, 2.41)

    words, vecs = store.vectors()

    assert vecs.shape == (2, 384)
    assert vecs.dtype == np.float32
    got = dict(zip(words, vecs))               
    assert np.allclose(got["cat"], cat)
    assert np.allclose(got["tax"], tax)
    store.close()


def test_vectors_empty(tmp_path):
    """Դատարկ բազան չի գցում vectors()-ը։"""
    store = WordStore(tmp_path / "empty.db")
    words, vecs = store.vectors()
    assert words == []
    assert vecs.shape == (0, 384)
    store.close()


def test_upsert_keeps_embedding(tmp_path):
    """Գոյություն ունեցող բառը թարմացնելիս (posterior) embedding-ը չի ջնջվում։"""
    store = WordStore(tmp_path / "test.db")
    cat = make_vec(1)
    store.upsert("cat", "a small animal", cat.tobytes(), 0, 2.0, 2.41)
    store.upsert("cat", "a small animal", None, 1, 2.5, 3.0)   
    words, vecs = store.vectors()
    assert np.allclose(vecs[0], cat)
    store.close()