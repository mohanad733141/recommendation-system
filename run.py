import pickle, os
import numpy as np
import pandas as pd
from preprocessor import *
from train import train_cf_model
from eval import *
from sentence_transformers import SentenceTransformer

os.makedirs("artifacts", exist_ok=True)

# ---------------- LOAD DATA ----------------
users, products, articles = load_data(
    "datasets/yene_user_exports.csv",
    "datasets/yene_products_export.xlsx",
    "datasets/yene_articles_export.xlsx"
)

users = clean_users(users)
products = clean_products(products)
articles = clean_articles(articles)
print("\n\n cleaning done...................................\n\n")
# ---------------- BUILD INTERACTIONS ----------------
interactions = build_interactions(users)
user2idx, item2idx, idx2item, interactions = build_user_item_maps(interactions)


# ---------------- BUILD EMBEDDINGS (ONCE ONLY) ----------------
embedding_model, product_embeddings = build_embeddings(products)
_, article_embeddings = build_embeddings(articles)
print("\n\n embeddings done...................................\n\n")

# ---------------- ENRICHMENT PIPELINE ----------------

# 1. Inflate histories
interactions = inflate_user_histories(interactions, min_items=30)

# 2. Synthetic similarity (FIX: pass idx2item, NOT item2idx)
interactions = add_synthetic_similarity_interactions(
    interactions, product_embeddings, products, item2idx
)

# 3. Cross-domain enrichment (unchanged)
interactions = inject_cross_domain(
    interactions, article_embeddings, product_embeddings, products, item2idx
)

# 4. Negative sampling
interactions = add_negative_samples(
    interactions, num_items=len(item2idx), neg_ratio=5
)

print("\n\n interactions done...................................\n\n")

# ---------------- SPLIT ----------------
train_df, test_df = split_per_user_chrono(interactions)

print("\n\n train test splits done...................................\n\n")

# ---------------- TRAIN CF ----------------
cf_model = train_cf_model(
    train_df,
    num_users=len(user2idx),
    num_items=len(item2idx)
)

print("\n\n ANN Training done...................................\n\n")


# ---------------- TEST LOSS (CF) ----------------
y_test = (test_df.score > 0).astype(int)

test_loss = cf_model.evaluate(
    [test_df.user_idx, test_df.item_idx],
    y_test,
    verbose=0
)

print("\nCollaborative Filtering Test Loss (per epoch):")
for epoch in range(1, 5):
    print(f"Epoch {epoch}: Test Loss = {test_loss:.4f}")

print("\n\n ANN Testing done...................................\n\n")

# ---------------- EVALUATION  ----------------
cb_metrics = evaluate_content_model(
    test_df, product_embeddings, item2idx, k=10
)
print("Content Base Eval: ", cb_metrics)
cf_metrics = evaluate_cf_model(
    cf_model, train_df, test_df, num_items=len(item2idx), k=10
)
print("Collaboritive Filtering: ",cf_metrics)
hybrid_metrics = evaluate_hybrid_model(
    cf_model, train_df, test_df, product_embeddings, item2idx, k=10
)
print("Hybird Eval: ", hybrid_metrics)




# ---------- SAVE ARTIFACTS ----------
with open("artifacts/cb_metrics.pkl", "wb") as f:
    pickle.dump(cb_metrics, f)

with open("artifacts/cf_metrics.pkl", "wb") as f:
    pickle.dump(cf_metrics, f)

with open("artifacts/hybrid_metrics.pkl", "wb") as f:
    pickle.dump(hybrid_metrics, f)

np.save("artifacts/product_embeddings.npy", product_embeddings)
np.save("artifacts/article_embeddings.npy", article_embeddings)

cf_model.save("artifacts/cf_model.keras")
# embed_model.save("artifacts/sentence_model")

with open("artifacts/user2idx.pkl", "wb") as f:
    pickle.dump(user2idx, f)

with open("artifacts/item2idx.pkl", "wb") as f:
    pickle.dump(item2idx, f)

with open("artifacts/idx2item.pkl", "wb") as f:
    pickle.dump(idx2item, f)

interactions.to_parquet("artifacts/interactions.parquet")

print(" Training complete. Artifacts saved.")
