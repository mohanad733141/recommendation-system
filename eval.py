# eval.py
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

def precision_at_k(ranked, truth, k):
    if not truth:
        return 0.0
    return len(set(ranked[:k]) & truth) / min(k, len(truth))

def recall_at_k(ranked, truth, k):
    if not truth:
        return 0.0
    return len(set(ranked[:k]) & truth) / len(truth)

def evaluate_content_model(test_df, embeddings, item2idx, k):
    sim = cosine_similarity(embeddings)
    results = []

    for u in test_df.user_idx.unique():
        truth = set(test_df[test_df.user_idx == u].item_idx)
        ranked = np.argsort(-sim.mean(axis=0))
        results.append([
            precision_at_k(ranked, truth, k),
            recall_at_k(ranked, truth, k)
        ])

    p, r = np.mean(results, axis=0)
    return {"precision@10": p, "recall@10": r, "f1@10": 2*p*r/(p+r+1e-9)}

def evaluate_cf_model(model, train_df, test_df, num_items, k):
    scores = []
    for u in test_df.user_idx.unique():
        seen = set(train_df[train_df.user_idx == u].item_idx)
        truth = set(test_df[test_df.user_idx == u].item_idx)

        s = model.predict(
            [np.full(num_items, u), np.arange(num_items)],
            verbose=0
        ).flatten()

        s[list(seen)] = -np.inf
        ranked = np.argsort(-s)
        scores.append([
            precision_at_k(ranked, truth, k),
            recall_at_k(ranked, truth, k)
        ])

    p, r = np.mean(scores, axis=0)
    return {"precision@10": p, "recall@10": r, "f1@10": 2*p*r/(p+r+1e-9)}

def evaluate_hybrid_model(model, train_df, test_df, embeddings, item2idx, k=10, w=0.7):
    scores = []
    cf_indices = np.arange(len(item2idx))      # indices safe for CF model
    cb_scores = embeddings[cf_indices].mean(axis=1)  # only these items

    for u in test_df.user_idx.unique():
        seen = set(train_df[train_df.user_idx == u].item_idx)
        truth = set(test_df[test_df.user_idx == u].item_idx)

        cf = model.predict(
            [np.full(len(cf_indices), u), cf_indices],
            verbose=0
        ).flatten()

        s = w * cf + (1 - w) * cb_scores
        s[list(seen)] = -np.inf
        ranked = np.argsort(-s)

        scores.append([
            precision_at_k(ranked, truth, k),
            recall_at_k(ranked, truth, k)
        ])

    p, r = np.mean(scores, axis=0)
    return {"precision@10": p, "recall@10": r, "f1@10": 2*p*r/(p+r+1e-9)}

