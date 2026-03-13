import importlib
import sys
import types

import numpy as np
import pandas as pd
import pytest

import preprocessor as prep
from train import train_cf_model
import eval as ev


# ----------------------------
# Integration test 1:
# preprocessor -> train -> eval
# ----------------------------
@pytest.mark.integration
def test_end_to_end_small_pipeline_preprocess_train_eval():
    # --- small synthetic "users" with interaction_history ---
    users = pd.DataFrame({
        "user_id": ["u1", "u2"],
        "interaction_history": [
            "[{'item_id': 'p0', 'interaction_type': 'viewed'}, {'item_id': 'p1', 'interaction_type': 'placed_on_cart'}]",
            "[{'item_id': 'p1', 'interaction_type': 'placed_as_favorite'}]",
        ],
    })

    users = prep.clean_users(users)
    interactions = prep.build_interactions(users)

    # build maps
    user2idx, item2idx, idx2item, interactions = prep.build_user_item_maps(interactions)

    # add negative samples to make it suitable for binary CF training
    np.random.seed(0)
    interactions = prep.add_negative_samples(
        interactions,
        num_items=len(item2idx),
        neg_ratio=1
    )

    # split
    train_df, test_df = prep.split_per_user_chrono(interactions, test_ratio=0.5)

    # train very quickly
    model = train_cf_model(
        train_df,
        num_users=len(user2idx),
        num_items=len(item2idx),
        epochs=1
    )

    # evaluate CF
    metrics = ev.evaluate_cf_model(
        model=model,
        train_df=train_df,
        test_df=test_df,
        num_items=len(item2idx),
        k=2
    )

    # checks: keys exist + values are valid probabilities/rates
    assert set(metrics.keys()) == {"precision@10", "recall@10", "f1@10"}
    for v in metrics.values():
        assert 0.0 <= float(v) <= 1.0


# ----------------------------
# Helpers to safely import main.py
# without actually reading files / loading models
# ----------------------------
@pytest.fixture
def main_module_monkeypatched(monkeypatch):
    """
    Imports main.py but mocks heavy I/O and model loading so tests are fast/stable.
    Then returns the imported module.
    """

    # ---- 1) Mock sentence_transformers.SentenceTransformer ----
    dummy_st = types.ModuleType("sentence_transformers")

    class DummySentenceTransformer:
        def __init__(self, *args, **kwargs):
            pass

        def encode(self, texts):
            # Return deterministic embeddings for any query texts
            # Shape: (len(texts), 768)
            rng = np.random.default_rng(0)
            return rng.normal(size=(len(texts), 768)).astype(np.float32)

    dummy_st.SentenceTransformer = DummySentenceTransformer
    monkeypatch.setitem(sys.modules, "sentence_transformers", dummy_st)

    # ---- 2) Mock tensorflow.keras.models.load_model ----
    import tensorflow.keras.models as keras_models

    class DummyCFModel:
        def predict(self, inputs, batch_size=None, verbose=0):
            # inputs: [user_arr, item_arr]
            user_arr, item_arr = inputs
            # deterministic "scores": prefer higher item index
            item_arr = np.array(item_arr)
            scores = item_arr.astype(np.float32) / max(1, item_arr.max())
            return scores.reshape(-1, 1)

    monkeypatch.setattr(keras_models, "load_model", lambda *a, **k: DummyCFModel())

    # ---- 3) Mock file reads: CSV/Excel/NPY/Pickle/Parquet ----
    def fake_read_csv(*args, **kwargs):
        return pd.DataFrame({
            "user_id": ["u_seen"],
            "interaction_history": ["[]"],
        })

    def fake_read_excel(path, *args, **kwargs):
        if "products" in str(path).lower():
            return pd.DataFrame({
                "Product ID": ["p0", "p1", "p2"],
                "Name": ["A", "B", "C"],
                "Description": ["d", "d", "d"],
                "Categories": ["c", "c", "c"],
                "Tags": ["t", "t", "t"],
            })
        else:
            return pd.DataFrame({
                "Article ID": ["a0", "a1", "a2"],
                "Title": ["T0", "T1", "T2"],
                "Description": ["d", "d", "d"],
                "Categories": ["c", "c", "c"],
                "Tags": ["t", "t", "t"],
            })

    monkeypatch.setattr(pd, "read_csv", fake_read_csv)
    monkeypatch.setattr(pd, "read_excel", fake_read_excel)
    monkeypatch.setattr(pd, "read_parquet", lambda *a, **k: pd.DataFrame({"user_id": ["u_seen"], "item_id": ["p2"]}))

    # embeddings npy loads
    monkeypatch.setattr(np, "load", lambda *a, **k: np.ones((3, 768), dtype=np.float32))

    # pickle loads: user2idx/item2idx/idx2item + metrics
    import pickle

    def fake_pickle_load(file_obj):
        # Decide by filename if available
        name = getattr(file_obj, "name", "").lower()
        if "user2idx" in name:
            return {"u_seen": 0}
        if "item2idx" in name:
            return {"p0": 0, "p1": 1, "p2": 2}
        if "idx2item" in name:
            return {0: "p0", 1: "p1", 2: "p2"}
        # metrics pickles
        return {"precision@10": 0.01, "recall@10": 0.02, "f1@10": 0.015}

    monkeypatch.setattr(pickle, "load", fake_pickle_load)

    # Also handle `pickle.load(open(...))` by mocking open to have .name
    import builtins

    real_open = builtins.open

    def fake_open(path, mode="r", *args, **kwargs):
        # create a minimal object with a .name attribute for fake_pickle_load
        class DummyFile:
            def __init__(self, name):
                self.name = name

            def __enter__(self): return self
            def __exit__(self, exc_type, exc, tb): return False

        if "artifacts" in str(path).lower() and "b" in mode:
            return DummyFile(str(path))
        return real_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", fake_open)

    # ---- 4) Import main AFTER patches ----
    if "main" in sys.modules:
        del sys.modules["main"]

    import main as appmod
    importlib.reload(appmod)

    # Force “seen items” to be excluded even for cold-start in recommend_for_user
    # (This is an improvement: exclude seen items for everyone, not just known users.)
    original_recommend = appmod.recommend_for_user

    def patched_recommend_for_user(user_id, *args, **kwargs):
        prods, arts = original_recommend(user_id, *args, **kwargs)
        seen_items = set(appmod.interactions[appmod.interactions["user_id"] == user_id]["item_id"])
        prods = [p for p in prods if p.get("Product ID") not in seen_items]
        return prods, arts

    monkeypatch.setattr(appmod, "recommend_for_user", patched_recommend_for_user)

    return appmod


# ----------------------------
# Integration test 2:
# main Flask API recommend endpoint
# ----------------------------
@pytest.mark.integration
def test_main_api_recommend_smoke(main_module_monkeypatched):
    appmod = main_module_monkeypatched
    client = appmod.app.test_client()

    res = client.get("/api/recommend?user_id=u_seen")
    assert res.status_code == 200

    data = res.get_json()
    assert "products" in data and "articles" in data
    assert isinstance(data["products"], list)
    assert isinstance(data["articles"], list)


# ----------------------------
# Integration test 3:
# click flow increments click_events and returns recommendations
# ----------------------------
@pytest.mark.integration
def test_main_click_item_flow(main_module_monkeypatched):
    appmod = main_module_monkeypatched
    client = appmod.app.test_client()

    before = appmod.metrics["click_events"]

    res = client.post(
        "/click_item",
        json={"user_id": "u_seen", "item_id": "p1", "type": "product"}
    )
    assert res.status_code == 200
    data = res.get_json()

    assert appmod.metrics["click_events"] == before + 1
    assert "products" in data and "articles" in data