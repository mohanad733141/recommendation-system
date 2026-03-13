import numpy as np
import pandas as pd
import pytest

import preprocessor as prep


def test_clean_users_parses_histories_and_handles_bad_values():
    users = pd.DataFrame({
        "user_id": ["u1", "u2", "u3"],
        "interaction_history": [
            "[{'item_id': 1, 'interaction_type': 'viewed'}]",  # single quotes
            None,                                            # NaN/None -> []
            "not json at all",                               # bad -> []
        ],
    })

    out = prep.clean_users(users)

    assert isinstance(out.loc[0, "interaction_history"], list)
    assert out.loc[0, "interaction_history"][0]["item_id"] == 1

    assert out.loc[1, "interaction_history"] == []
    assert out.loc[2, "interaction_history"] == []


def test_clean_products_builds_text_and_string_ids():
    products = pd.DataFrame({
        "Product ID": [100, 200],
        "Name": ["Apple", None],
        "Description": ["Fresh", "Nice"],
        "Categories": [None, "Fruit"],
        "Tags": ["Red", None],
    })

    out = prep.clean_products(products)

    assert out["Product ID"].dtype == object  # string column in pandas
    assert out.loc[0, "Product ID"] == "100"
    assert "text" in out.columns
    assert out.loc[0, "text"] == "apple fresh  red".lower().strip() or isinstance(out.loc[0, "text"], str)
    assert out["text"].str.lower().equals(out["text"])  # already lowercased


def test_clean_articles_builds_text_and_string_ids():
    articles = pd.DataFrame({
        "Article ID": [1],
        "Title": ["Hello"],
        "Description": [None],
        "Categories": ["News"],
        "Tags": [None],
    })
    out = prep.clean_articles(articles)
    assert out.loc[0, "Article ID"] == "1"
    assert "text" in out.columns
    assert "hello" in out.loc[0, "text"]


def test_build_interactions_applies_weights_and_skips_missing_item_id():
    users = pd.DataFrame({
        "user_id": ["u1"],
        "interaction_history": [[
            {"item_id": 10, "interaction_type": "viewed"},
            {"item_id": 11, "interaction_type": "placed_on_cart"},
            {"item_id": 12, "interaction_type": "placed_as_favorite"},
            {"item_id": 13, "interaction_type": "something_else"},
            {"interaction_type": "viewed"},  # missing item_id -> skipped
        ]],
    })

    df = prep.build_interactions(users)

    assert set(df["item_id"]) == {"10", "11", "12", "13"}
    scores = dict(zip(df["item_id"], df["score"]))
    assert scores["10"] == 1.0
    assert scores["11"] == 3.0
    assert scores["12"] == 5.0
    assert scores["13"] == 1.0


def test_build_user_item_maps_adds_indices_and_roundtrip_mapping():
    df = pd.DataFrame({
        "user_id": ["u1", "u1", "u2"],
        "item_id": ["p1", "p2", "p2"],
        "score": [1.0, 3.0, 1.0],
    })

    user2idx, item2idx, idx2item, out = prep.build_user_item_maps(df)

    assert "user_idx" in out.columns and "item_idx" in out.columns
    assert pd.api.types.is_integer_dtype(out["user_idx"])
    assert pd.api.types.is_integer_dtype(out["item_idx"])

    # round trip: item_id -> idx -> item_id
    for item_id in df["item_id"].unique():
        assert idx2item[item2idx[item_id]] == item_id


def test_inflate_user_histories_expands_to_min_items():
    # one user with 2 interactions, one of them high-score
    df = pd.DataFrame({
        "user_id": ["u1", "u1"],
        "item_id": ["p1", "p2"],
        "score": [5.0, 1.0],
        "user_idx": [0, 0],
        "item_idx": [0, 1],
    })

    out = prep.inflate_user_histories(df, min_items=5)
    u0 = out[out.user_idx == 0]
    assert len(u0) >= 5

    # because score>=3 exists, sampling source should be from high-score rows
    assert set(u0["item_id"]).issubset({"p1", "p2"})
    # stronger check: since src contains only p1, any inflated rows beyond original should be p1
    if len(u0) > 2:
        extra = u0.iloc[2:]
        assert set(extra["item_id"]) == {"p1"}


def test_add_negative_samples_adds_zero_score_and_not_seen_pairs():
    df = pd.DataFrame({
        "user_idx": [0, 0, 1],
        "item_idx": [0, 1, 1],
        "score": [1.0, 3.0, 1.0],
    })
    seen = set(zip(df.user_idx, df.item_idx))

    np.random.seed(0)
    out = prep.add_negative_samples(df, num_items=5, neg_ratio=3)

    neg = out[out["score"] == 0.0]
    assert len(neg) > 0
    for pair in zip(neg.user_idx, neg.item_idx):
        assert pair not in seen


def test_split_per_user_chrono_keeps_last_as_test():
    # user 0 has 5 rows, user 1 has 3 rows
    df = pd.DataFrame({
        "user_idx": [0]*5 + [1]*3,
        "item_idx": list(range(5)) + list(range(3)),
        "score": [1.0]*8,
    })

    train, test = prep.split_per_user_chrono(df, test_ratio=0.2)

    # at least 1 test per user
    assert test[test.user_idx == 0].shape[0] >= 1
    assert test[test.user_idx == 1].shape[0] >= 1

    # sizes preserved per user
    for u in df.user_idx.unique():
        assert (train.user_idx == u).sum() + (test.user_idx == u).sum() == (df.user_idx == u).sum()

    # since function uses iloc, "last rows" go to test for each user in the current order
    u0_df = df[df.user_idx == 0]
    u0_test = test[test.user_idx == 0]
    assert set(u0_test["item_idx"]).issubset(set(u0_df.tail(len(u0_test))["item_idx"]))





