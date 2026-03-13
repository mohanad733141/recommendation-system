import numpy as np
import pandas as pd
import pytest

import eval as ev


# ---------- Basic metric unit tests ----------

def test_precision_at_k_basic():
    ranked = [1, 2, 3, 4]
    truth = {2, 4}
    assert ev.precision_at_k(ranked, truth, k=2) == 0.5


def test_recall_at_k_basic():
    ranked = [1, 2, 3, 4]
    truth = {2, 4}
    assert ev.recall_at_k(ranked, truth, k=2) == 0.5


def test_precision_recall_empty_truth_is_zero():
    ranked = [1, 2, 3]
    truth = set()
    assert ev.precision_at_k(ranked, truth, k=5) == 0.0
    assert ev.recall_at_k(ranked, truth, k=5) == 0.0


def test_precision_at_k_uses_min_k_len_truth():
    ranked = [1, 2, 3, 4, 5]
    truth = {1}
    assert ev.precision_at_k(ranked, truth, k=5) == 1.0


# ---------- Dummy model for CF tests ----------

class DummyModel:
    """
    Returns deterministic scores: score(item) = item index.
    So highest item index is ranked first.
    """
    def predict(self, inputs, verbose=0):
        users, items = inputs
        items = np.asarray(items)
        return items.reshape(-1, 1).astype(float)


# ---------- CF evaluation tests ----------

def test_evaluate_cf_model_excludes_seen_items():
    model = DummyModel()

    train_df = pd.DataFrame({
        "user_idx": [0],
        "item_idx": [4],
        "score": [1.0]
    })

    test_df = pd.DataFrame({
        "user_idx": [0],
        "item_idx": [3],
        "score": [1.0]
    })

    res = ev.evaluate_cf_model(model, train_df, test_df, num_items=5, k=1)

    assert res["precision@10"] == pytest.approx(1.0, abs=1e-6)
    assert res["recall@10"] == pytest.approx(1.0, abs=1e-6)
    assert res["f1@10"] == pytest.approx(1.0, abs=1e-6)


def test_evaluate_cf_model_returns_valid_numbers():
    model = DummyModel()

    train_df = pd.DataFrame({
        "user_idx": [0],
        "item_idx": [0],
        "score": [1.0]
    })

    test_df = pd.DataFrame({
        "user_idx": [0],
        "item_idx": [1],
        "score": [1.0]
    })

    res = ev.evaluate_cf_model(model, train_df, test_df, num_items=3, k=2)

    assert set(res.keys()) == {"precision@10", "recall@10", "f1@10"}
    assert 0.0 <= res["precision@10"] <= 1.0
    assert 0.0 <= res["recall@10"] <= 1.0
    assert 0.0 <= res["f1@10"] <= 1.0


# ---------- Hybrid evaluation test ----------

def test_evaluate_hybrid_model_runs_and_outputs_in_range():
    model = DummyModel()

    train_df = pd.DataFrame({
        "user_idx": [0],
        "item_idx": [0],
        "score": [1.0]
    })

    test_df = pd.DataFrame({
        "user_idx": [0],
        "item_idx": [1],
        "score": [1.0]
    })

    item2idx = {"0": 0, "1": 1, "2": 2}

    embeddings = np.array([
        [0.1, 0.2],
        [0.3, 0.4],
        [0.5, 0.6],
    ], dtype=float)

    res = ev.evaluate_hybrid_model(
        model=model,
        train_df=train_df,
        test_df=test_df,
        embeddings=embeddings,
        item2idx=item2idx,
        k=2,
        w=0.7
    )

    assert 0.0 <= res["precision@10"] <= 1.0
    assert 0.0 <= res["recall@10"] <= 1.0
    assert 0.0 <= res["f1@10"] <= 1.0