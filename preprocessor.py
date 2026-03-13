# preprocessor.py
import json
import random
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------- LOAD DATA ----------------
def load_data(user_csv, product_excel, article_excel):
    return (
        pd.read_csv(user_csv),
        pd.read_excel(product_excel),
        pd.read_excel(article_excel),
    )

# ---------------- CLEAN USERS ----------------
def clean_users(users):
    users = users.copy()
    users["interaction_history"] = users["interaction_history"].fillna("[]")

    def parse(x):
        try:
            return json.loads(x.replace("'", '"'))
        except Exception:
            return []

    users["interaction_history"] = users["interaction_history"].apply(parse)
    return users

# ---------------- CLEAN PRODUCTS ----------------
def clean_products(products):
    products = products.copy()
    products["Product ID"] = products["Product ID"].astype(str)

    for col in ["Name", "Description", "Categories", "Tags"]:
        if col in products:
            products[col] = products[col].fillna("").astype(str)

    products["text"] = (
        products["Name"] + " " +
        products["Description"] + " " +
        products["Categories"] + " " +
        products["Tags"]
    ).str.lower().str.strip()

    return products

# ---------------- CLEAN ARTICLES ----------------
def clean_articles(articles):
    articles = articles.copy()
    articles["Article ID"] = articles["Article ID"].astype(str)

    for col in ["Title", "Description", "Categories", "Tags"]:
        if col in articles:
            articles[col] = articles[col].fillna("").astype(str)

    articles["text"] = (
        articles["Title"] + " " +
        articles["Description"] + " " +
        articles["Categories"] + " " +
        articles["Tags"]
    ).str.lower().str.strip()

    return articles

# ---------------- BUILD INTERACTIONS ----------------
def build_interactions(users):
    rows = []
    weight = {"viewed": 1.0, "placed_on_cart": 3.0, "placed_as_favorite": 5.0}

    for _, u in users.iterrows():
        for it in u["interaction_history"]:
            if "item_id" not in it:
                continue
            rows.append({
                "user_id": u["user_id"],
                "item_id": str(it["item_id"]),
                "score": weight.get(it.get("interaction_type"), 1.0)
            })

    return pd.DataFrame(rows)

# ---------------- INDEX MAPS ----------------
def build_user_item_maps(df):
    user2idx = {u: i for i, u in enumerate(df.user_id.unique())}
    item2idx = {i: j for j, i in enumerate(df.item_id.unique())}
    idx2item = {j: i for i, j in item2idx.items()}

    df = df.copy()
    df["user_idx"] = df.user_id.map(user2idx)
    df["item_idx"] = df.item_id.map(item2idx)

    # Safety check
    df = df[df["item_idx"].notnull()]
    df["item_idx"] = df["item_idx"].astype(int)

    return user2idx, item2idx, idx2item, df


# ---------------- EMBEDDINGS ----------------
def build_embeddings(df, model_name="all-mpnet-base-v2"):
    model = SentenceTransformer(model_name)
    emb = model.encode(
        df["text"].tolist(),
        normalize_embeddings=True,
        show_progress_bar=True
    )
    return model, emb

# ---------------- INFLATE HISTORIES ----------------
def inflate_user_histories(df, min_items=25):
    rows = []
    for u in df.user_idx.unique():
        u_df = df[df.user_idx == u]
        if len(u_df) >= min_items:
            continue

        src = u_df[u_df.score >= 3.0]
        if src.empty:
            src = u_df

        extra = src.sample(min_items - len(u_df), replace=True)
        for _, r in extra.iterrows():
            rows.append(r.to_dict())

    if rows:
        df = pd.concat([df, pd.DataFrame(rows)], ignore_index=True)
    return df


# ---------------- SYNTHETIC SIMILARITY ----------------
def add_synthetic_similarity_interactions(df, embeddings, products, item2idx, top_k=5):
    rows = []
    sim = cosine_similarity(embeddings)
    for _, r in df.iterrows():
        src = r.item_idx
        for j in np.argsort(-sim[src])[1:top_k+1]:
            item_id = products["Product ID"].iloc[j]
            if item_id in item2idx:
                rows.append({
                    "user_id": r.user_id,
                    "item_id": item_id,
                    "score": r.score * 0.7,
                    "user_idx": r.user_idx,
                    "item_idx": item2idx[item_id] 
                })
    if rows:
        df = pd.concat([df, pd.DataFrame(rows)], ignore_index=True)
    return df

# ---------------- CROSS-DOMAIN ----------------
def inject_cross_domain(df, article_emb, product_emb, products, item2idx, top_k=5):
    rows = []
    sim = cosine_similarity(article_emb, product_emb)
    for u in df.user_idx.unique():
        scores = sim.mean(axis=0)
        top_indices = np.argsort(-scores)[:top_k]
        for p in top_indices:
            item_id = products.iloc[p]["Product ID"]
            if item_id in item2idx:
                rows.append({
                    "user_id": df[df.user_idx==u].iloc[0].user_id,
                    "item_id": item_id,
                    "score": 3.0,
                    "user_idx": u,
                    "item_idx": item2idx[item_id]  
                })
    if rows:
        df = pd.concat([df, pd.DataFrame(rows)], ignore_index=True)
    return df


# ---------------- NEGATIVE SAMPLING ----------------
def add_negative_samples(df, num_items, neg_ratio=4):
    rows = []
    seen = set(zip(df.user_idx, df.item_idx))
    for _, r in df.iterrows():
        for _ in range(neg_ratio):
            j = np.random.randint(0, num_items)
            if (r.user_idx, j) not in seen:
                rows.append({"user_idx": r.user_idx, "item_idx": j, "score": 0.0})
    if rows:
        df = pd.concat([df, pd.DataFrame(rows)], ignore_index=True)
    return df

# ---------------- SPLIT ----------------
def split_per_user_chrono(df, test_ratio=0.2):
    train, test = [], []
    for u in df.user_idx.unique():
        u_df = df[df.user_idx == u]
        n_test = max(1, int(len(u_df) * test_ratio))
        test.append(u_df.iloc[-n_test:])
        train.append(u_df.iloc[:-n_test])
    return pd.concat(train), pd.concat(test)
