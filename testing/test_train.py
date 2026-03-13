import numpy as np
import pandas as pd
import pytest


from train import train_cf_model


def make_tiny_df():
    # Small dataset with both positive and negative labels after (score > 0)
    return pd.DataFrame({
        "user_idx": [0, 0, 1, 1],
        "item_idx": [0, 1, 0, 1],
        "score":    [1.0, 0.0, 2.0, 0.0],
    })


def test_train_cf_model_returns_model_and_is_compiled():
    df = make_tiny_df()
    model = train_cf_model(df, num_users=2, num_items=2, emb_dim=8, epochs=1)

    # Keras model has an optimizer once compiled
    assert hasattr(model, "optimizer")
    assert model.optimizer is not None
    assert model.loss is not None


def test_train_cf_model_input_output_shapes():
    df = make_tiny_df()
    model = train_cf_model(df, num_users=2, num_items=2, emb_dim=8, epochs=1)

    # Two inputs: user and item
    assert len(model.inputs) == 2
    assert model.inputs[0].shape[-1] == 1
    assert model.inputs[1].shape[-1] == 1

    # One output with shape (batch, 1)
    assert model.output_shape[-1] == 1


def test_train_cf_model_prediction_range_is_probability():
    df = make_tiny_df()
    model = train_cf_model(df, num_users=2, num_items=2, emb_dim=8, epochs=1)

    preds = model.predict([df.user_idx, df.item_idx], verbose=0)
    assert preds.min() >= 0.0
    assert preds.max() <= 1.0


def test_train_cf_model_trains_without_crashing_on_tiny_data():
    df = make_tiny_df()
    model = train_cf_model(df, num_users=2, num_items=2, emb_dim=8, epochs=1)
    assert model is not None


def test_train_cf_model_missing_required_columns_raises():
    df = make_tiny_df().drop(columns=["user_idx"])
    with pytest.raises(Exception):
        train_cf_model(df, num_users=2, num_items=2, emb_dim=8, epochs=1)