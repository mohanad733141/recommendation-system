# train.py
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Embedding, Flatten, Dense, Dropout, Concatenate
from tensorflow.keras.optimizers import Adam

def train_cf_model(df, num_users, num_items, emb_dim=64, epochs=10):
    u = Input((1,))
    i = Input((1,))

    ue = Embedding(num_users, emb_dim)(u)
    ie = Embedding(num_items, emb_dim)(i)

    x = Concatenate()([Flatten()(ue), Flatten()(ie)])
    x = Dense(128, activation="relu")(x)
    x = Dropout(0.2)(x)
    x = Dense(64, activation="relu")(x)
    out = Dense(1, activation="sigmoid")(x)

    model = Model([u, i], out)
    model.compile(
        optimizer=Adam(1e-3),
        loss="binary_crossentropy"
    )

    y = (df.score > 0).astype(int)

    model.fit(
        [df.user_idx, df.item_idx],
        y,
        batch_size=256,
        epochs=epochs,
        shuffle=True,
        verbose=1
    )
    return model
