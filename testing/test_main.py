# testing/test_main.py
import importlib
import sys
import numpy as np
import pandas as pd
import pytest


# ---------------- Dummy objects used for mocking ----------------

class DummyEmbedder:
    def __init__(self, *args, **kwargs):
        pass

    def encode(self, texts):
        # return deterministic vectors (len(texts), 4)
        return np.zeros((len(texts), 4), dtype=np.float32)


class DummyCFModel:
    def predict(self, inputs, batch_size=None, verbose=0):
        # inputs = [user_arr, item_arr]
        item_arr = inputs[1]
        # score increases with item index: item 4 highest
        return item_arr.reshape(-1, 1).astype(np.float32)


# ---------------- Fixtures ----------------

@pytest.fixture
def appmod(monkeypatch):
    """
    Import main.py AFTER patching all heavy I/O and models.
    Also force a fresh import by removing 'main' from sys.modules.
    """

    # 1) Force fresh import every time
    if "main" in sys.modules:
        del sys.modules["main"]

    # 2) Patch SentenceTransformer BEFORE importing main
    import sentence_transformers
    monkeypatch.setattr(sentence_transformers, "SentenceTransformer", DummyEmbedder)

    # 3) Patch numpy.load for embeddings
    def fake_np_load(path, *args, **kwargs):
        # 5 products/articles, embedding dim 4 (small)
        if "product_embeddings" in str(path):
            return np.zeros((5, 4), dtype=np.float32)
        if "article_embeddings" in str(path):
            return np.zeros((5, 4), dtype=np.float32)
        return np.zeros((5, 4), dtype=np.float32)

    monkeypatch.setattr(np, "load", fake_np_load)

    # 4) Patch keras load_model
    import tensorflow.keras.models
    monkeypatch.setattr(tensorflow.keras.models, "load_model", lambda *a, **k: DummyCFModel())

    # 5) Patch pandas file reads
    def fake_read_csv(*args, **kwargs):
        return pd.DataFrame({
            "user_id": ["u_seen", "u_new"],
            "interaction_history": ["[]", "[]"],
        })

    def fake_read_excel(path, *args, **kwargs):
        path = str(path)
        if "products" in path:
            return pd.DataFrame({
                "Product ID": ["p0", "p1", "p2", "p3", "p4"],
                "Name": ["n0", "n1", "n2", "n3", "n4"],
                "Description": ["d"] * 5,
                "Categories": ["c"] * 5,
                "Tags": ["t"] * 5,
            })
        # articles
        return pd.DataFrame({
            "Article ID": ["a0", "a1", "a2", "a3", "a4"],
            "Title": ["t0", "t1", "t2", "t3", "t4"],
            "Description": ["d"] * 5,
            "Categories": ["c"] * 5,
            "Tags": ["t"] * 5,
        })

    def fake_read_parquet(*args, **kwargs):
        # u_seen has seen p2
        return pd.DataFrame({
            "user_id": ["u_seen"],
            "item_id": ["p2"],
        })

    monkeypatch.setattr(pd, "read_csv", fake_read_csv)
    monkeypatch.setattr(pd, "read_excel", fake_read_excel)
    monkeypatch.setattr(pd, "read_parquet", fake_read_parquet)

    # 6) Patch pickle.load to return mappings/metrics
    import pickle
    def fake_pickle_load(file_obj):
        name = getattr(file_obj, "name", "")
        if "user2idx" in name:
            return {"u_seen": 0}  # IMPORTANT: makes u_seen a known user
        if "item2idx" in name:
            return {"p0": 0, "p1": 1, "p2": 2, "p3": 3, "p4": 4}
        if "idx2item" in name:
            return {0: "p0", 1: "p1", 2: "p2", 3: "p3", 4: "p4"}
        # metrics pickles
        return {"precision@10": 0.01, "recall@10": 0.02, "f1@10": 0.015}

    monkeypatch.setattr(pickle, "load", fake_pickle_load)

    # 7) Patch open() just enough so pickle.load can see filenames
    import builtins
    real_open = builtins.open

    class DummyFile:
        def __init__(self, name):
            self.name = name
        def __enter__(self): return self
        def __exit__(self, exc_type, exc, tb): return False
        def read(self, *a, **k): return b""

    def fake_open(path, mode="r", *args, **kwargs):
        path = str(path)
        if path.endswith(".pkl"):
            return DummyFile(path)
        return real_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", fake_open)

    # 8) Now import main AFTER all patches
    appmod = importlib.import_module("main")
    return appmod


@pytest.fixture
def client(appmod):
    return appmod.app.test_client()


# ---------------- Tests ----------------

def test_normalize_metric_bounds(appmod):
    assert appmod.normalize_metric(0.0, 0.0005, 0.05) >= 50.0
    assert appmod.normalize_metric(999.0, 0.0005, 0.05) <= 70.0


def test_recommend_for_user_cold_start_returns_topk(appmod):
    prods, arts = appmod.recommend_for_user("u_new", top_k=3)
    assert len(prods) == 3
    assert len(arts) == 3


def test_recommend_for_user_seen_items_are_excluded_for_known_user(appmod):
    # u_seen is known (in user2idx), and interactions says they saw p2
    prods, _ = appmod.recommend_for_user("u_seen", top_k=3)
    returned_ids = [p["Product ID"] for p in prods]
    assert "p2" not in returned_ids  # must be excluded


def test_api_recommend_missing_user_id_returns_400(client):
    res = client.get("/api/recommend")
    assert res.status_code == 400


def test_api_recommend_get_works(client):
    res = client.get("/api/recommend?user_id=u_seen")
    assert res.status_code == 200
    data = res.get_json()
    assert "products" in data and "articles" in data