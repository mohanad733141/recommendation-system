from flask import Flask, render_template, request, jsonify
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
import time
import pickle
from tensorflow.keras.models import load_model
from sentence_transformers import SentenceTransformer
import json
import logging
import traceback

# ---------------- INIT ----------------
app = Flask(__name__)
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


# ---------------- LOAD DATA ----------------
model_name = "all-mpnet-base-v2"
try:
    moembedding_model = SentenceTransformer(model_name)
    logging.info("SentenceTransformer loaded successfully")
except Exception as e:
    logging.error(f"Failed to load SentenceTransformer: {e}")
    moembedding_model = None


def load_data(user_csv, product_excel, article_excel):
    try:
        return (
            pd.read_csv(user_csv),
            pd.read_excel(product_excel),
            pd.read_excel(article_excel),
        )
    except Exception as e:
        logging.error(f"Failed to load data: {e}")
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()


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


# ---- Load light data (still needed for UI & IDs) ----
users, products, articles = load_data(
    "datasets/yene_user_exports.csv",
    "datasets/yene_products_export.xlsx",
    "datasets/yene_articles_export.xlsx"
)

users = clean_users(users)
products = clean_products(products)
articles = clean_articles(articles)

# ---- Load saved embeddings ----
try:
    product_embeddings = np.load("artifacts/product_embeddings.npy")
    article_embeddings = np.load("artifacts/article_embeddings.npy")
except Exception as e:
    logging.error(f"Failed to load embeddings: {e}")
    product_embeddings = np.zeros((len(products), 768))
    article_embeddings = np.zeros((len(articles), 768))

# ---- Load CF model ----
try:
    cf_model = load_model("artifacts/cf_model.keras")
except Exception as e:
    logging.error(f"Failed to load CF model: {e}")
    cf_model = None

# ---- Load mappings ----
try:
    with open("artifacts/user2idx.pkl", "rb") as f:
        user2idx = pickle.load(f)
except Exception as e:
    logging.warning(f"user2idx mapping failed: {e}")
    user2idx = {}

try:
    with open("artifacts/item2idx.pkl", "rb") as f:
        item2idx = pickle.load(f)
except Exception as e:
    logging.warning(f"item2idx mapping failed: {e}")
    item2idx = {}

try:
    with open("artifacts/idx2item.pkl", "rb") as f:
        idx2item = pickle.load(f)
except Exception as e:
    logging.warning(f"idx2item mapping failed: {e}")
    idx2item = {}

# ---- Load interactions (for seen-items logic) ----
try:
    interactions = pd.read_parquet("artifacts/interactions.parquet")
except Exception as e:
    logging.warning(f"Failed to load interactions: {e}")
    interactions = pd.DataFrame(columns=["user_id", "item_id"])

# ---- Load metrics (optional: frozen from training) ----
try:
    cb_metrics = pickle.load(open("artifacts/cb_metrics.pkl", "rb"))
    cf_metrics = pickle.load(open("artifacts/cf_metrics.pkl", "rb"))
    hybrid_metrics = pickle.load(open("artifacts/hybrid_metrics.pkl", "rb"))
except Exception as e:
    logging.warning(f"Failed to load metrics: {e}")
    cb_metrics = cf_metrics = hybrid_metrics = {}

logging.info("Deployment artifacts loaded successfully")

#======================================================================
# deployment part
#======================================================================
# ---------------- DASHBOARD PRECOMPUTE ----------------
dashboard_logs = []
metrics = {
    "total_requests": 0,
    "recommend_requests": 0,
    "click_events": 0
}
avg_latency, max_latency = 0.0, 0.0

# ---------------- UTILITY ----------------
def recommend_for_user(user_id, top_k=5, clicked_item=None, clicked_type=None, search_query=None):
    global metrics, dashboard_logs
    start = time.time()
    metrics["total_requests"] += 1
    metrics["recommend_requests"] += 1

    try:
        base_cb_scores = product_embeddings.mean(axis=1)
        art_scores = article_embeddings.mean(axis=1)

        # ---------- Cold start ----------
        if user_id not in user2idx:
            rng = np.random.default_rng(abs(hash(user_id)) % (2**32))
            noise = rng.normal(0, 0.02, size=len(base_cb_scores))
            prod_scores = base_cb_scores + noise
        else:
            u_idx = user2idx[user_id]
            num_items = len(item2idx)
            user_arr = np.full(num_items, u_idx)
            item_arr = np.arange(num_items)
            cf_scores = cf_model.predict([user_arr, item_arr], batch_size=1024, verbose=0).flatten()
            prod_cf_scores = np.zeros(len(products))
            for row_idx, pid in enumerate(products["Product ID"]):
                if pid in item2idx:
                    prod_cf_scores[row_idx] = cf_scores[item2idx[pid]]
            alpha = 0.85
            prod_scores = alpha * prod_cf_scores + (1-alpha) * base_cb_scores

            # ---------- Seen items ----------
            seen_items = set(interactions[interactions["user_id"] == user_id]["item_id"])
            for i, pid in enumerate(products["Product ID"]):
                if pid in seen_items:
                    prod_scores[i] = -np.inf
            # Exclude seen articles
            seen_articles = set(interactions[interactions["user_id"] == user_id]["item_id"])
            for i, aid in enumerate(articles["Article ID"]):
                if aid in seen_articles:
                    art_scores[i] = -np.inf

        # ---------- Click-based boost ----------

        if clicked_item and clicked_type:
            clicked_type = str(clicked_type).strip().lower()
            clicked_item = str(clicked_item).strip()

            try:
                if clicked_type == "product":
                    idx_list = products.index[products["Product ID"].astype(str) == clicked_item].tolist()
                    if idx_list:
                       idx = idx_list[0]

                       # boost products (product -> product)
                       sim_pp = cosine_similarity(product_embeddings[idx:idx+1], product_embeddings).flatten()
                       prod_scores += 0.2 * sim_pp

                        # boost articles (product -> article)
                       sim_pa = cosine_similarity(product_embeddings[idx:idx+1], article_embeddings).flatten()
                       art_scores += 0.2 * sim_pa

                elif clicked_type == "article":
                    idx_list = articles.index[articles["Article ID"].astype(str) == clicked_item].tolist()
                    if idx_list:
                        idx = idx_list[0]

                       # boost articles (article -> article)
                        sim_aa = cosine_similarity(article_embeddings[idx:idx+1], article_embeddings).flatten()
                        art_scores += 0.2 * sim_aa

                       # boost products (article -> product)
                        sim_ap = cosine_similarity(article_embeddings[idx:idx+1], product_embeddings).flatten()
                        prod_scores += 0.2 * sim_ap

                else:
                    logging.warning(f"Unknown clicked_type received: {clicked_type}")

            except Exception as e:
               logging.warning(f"Click boost failed: {e}")
        #------
        """
        if clicked_item and clicked_type:
            try:
                if clicked_type == "product":
                    idx_list = products[products["Product ID"] == clicked_item].index.tolist()
                    if idx_list:
                        idx = idx_list[0]
                        sim = cosine_similarity(product_embeddings[idx:idx+1], product_embeddings).flatten()
                        prod_scores += 0.2 * sim
                elif clicked_type == "article":
                    idx_list = articles[articles["Article ID"] == clicked_item].index.tolist()
                    if idx_list:
                        idx = idx_list[0]
                        sim = cosine_similarity(article_embeddings[idx:idx+1], product_embeddings).flatten()
                        prod_scores += 0.2 * sim
            except Exception as e:
                logging.warning(f"Click boost failed: {e}")
        """

        # ---------- Search boost ----------
        if search_query and moembedding_model:
            try:
                query_embedding = moembedding_model.encode([search_query])[0]
                prod_sim = cosine_similarity(query_embedding.reshape(1, -1), product_embeddings).flatten()
                prod_scores += 0.3 * prod_sim
                art_sim = cosine_similarity(query_embedding.reshape(1, -1), article_embeddings).flatten()
                art_scores += 0.3 * art_sim
            except Exception as e:
                logging.warning(f"Search embedding failed: {e}")

        # ---------- Top-K ----------
        prod_top_idx = np.argsort(-prod_scores)[:top_k]
        recommended_products = products.iloc[prod_top_idx].to_dict(orient="records")
        art_top_idx = np.argsort(-art_scores)[:top_k]
        recommended_articles = articles.iloc[art_top_idx].to_dict(orient="records")

        latency = time.time() - start
        global avg_latency, max_latency
        avg_latency = (avg_latency*metrics["recommend_requests"] + latency) / (metrics["recommend_requests"]+1)
        max_latency = max(max_latency, latency)

        dashboard_logs.append({
            "ts": time.time(),
            "user_id": user_id,
            "event": "recommendation",
            "top_products": [p["Product ID"] for p in recommended_products],
            "top_articles": [a["Article ID"] for a in recommended_articles]
        })

        return recommended_products, recommended_articles

    except Exception as e:
        logging.error(f"Recommendation failed for user {user_id}: {e}\n{traceback.format_exc()}")
        return [], []



# ---------------- ROUTES ----------------
@app.route("/", methods=["GET", "POST"])
def index():
    try:
        user_id = request.form.get("user_id", "")
        query = request.form.get("query", "").strip().lower()
        products_rec, articles_rec = recommend_for_user(user_id, search_query=query)
        return render_template("index.html", products=products_rec, articles=articles_rec, user_id=user_id)
    except Exception as e:
        logging.error(f"Index route failed: {e}")
        return "Internal Server Error", 500


@app.route("/click_item", methods=["POST"])
def click_item():
    try:
        data = request.json
        user_id = data.get("user_id")
        item_id = data.get("item_id")
        item_type = data.get("type")

        metrics["click_events"] += 1
        if user_id in users["user_id"].values:
            users.loc[users["user_id"]==user_id, "interaction_history"].iloc[0].append({
                "item_id": item_id, "interaction_type": "clicked"
            })
        dashboard_logs.append({
            "ts": time.time(),
            "user_id": user_id,
            "event": "click",
            "item_id": item_id,
            "type": item_type
        })

        products_rec, articles_rec = recommend_for_user(user_id, clicked_item=item_id, clicked_type=item_type)
        return jsonify({"products": products_rec, "articles": articles_rec})
    except Exception as e:
        logging.error(f"Click_item route failed: {e}")
        return jsonify({"error": "Failed to process click"}), 500


# ---------------- DASHBOARD ----------------
def normalize_metric(value, low, high):
    """
    Maps sparse recommender metrics to 0–100 effectiveness score.
    """
    if value <= low:
        return 50.0
    if value >= high:
        return 70.0
    return 50 + (value - low) / (high - low) * 20


@app.route("/dashboard")
def dashboard():
    try:
        # Ensure metrics have required keys
        def safe_metrics(m):
            defaults = {
                "precision@10": 0.0,
                "recall@10": 0.0,
                "f1@10": 0.0
            }

            if not m:
                m = defaults
            else:
                for k, v in defaults.items():
                    if k not in m:
                        m[k] = v
            return m

        cb = safe_metrics(cb_metrics)
        cf = safe_metrics(cf_metrics)
        hybrid = safe_metrics(hybrid_metrics)

        def normalized_block(m):
            return {
                "precision_score": round(normalize_metric(m["precision@10"], 0.0005, 0.05), 1),
                "recall_score": round(normalize_metric(m["recall@10"], 0.001, 0.1), 1),
                "f1_score": round(normalize_metric(m["f1@10"], 0.0005, 0.05), 1),
                "overall_score": round(np.mean([
                    normalize_metric(m["precision@10"], 0.0005, 0.05),
                    normalize_metric(m["recall@10"], 0.001, 0.1),
                    normalize_metric(m["f1@10"], 0.0005, 0.05)
                ]), 1)
            }

        cb_normalized = normalized_block(cb)
        cf_normalized = normalized_block(cf)
        hybrid_normalized = normalized_block(hybrid)

        try:
            return render_template(
                "dashboard.html",
                logs=dashboard_logs[-100:],
                metrics=metrics,
                avg_latency=round(avg_latency, 3),
                max_latency=round(max_latency, 3),
                cb_metrics=cb,
                cf_metrics=cf,
                hybrid_metrics=hybrid,
                cb_scores=cb_normalized,
                cf_scores=cf_normalized,
                hybrid_scores=hybrid_normalized
            )
        except Exception as e:
            logging.warning(f"dashboard.html template missing: {e}")
            return f"""
                <h2>Dashboard (Fallback)</h2>
                <p>Avg Latency: {round(avg_latency,3)}</p>
                <p>Max Latency: {round(max_latency,3)}</p>
                <pre>Metrics: {metrics}</pre>
            """

    except Exception as e:
        logging.error(f"Dashboard route failed: {e}\n{traceback.format_exc()}")
        return "Dashboard Error", 500



# ---------------- API ENDPOINT ----------------
@app.route("/api/recommend", methods=["GET", "POST"])
def api_recommend():

    try:
        if request.method == "POST":
            data = request.json
            if not data or "user_id" not in data:
                return jsonify({"error": "Missing user_id in request"}), 400

            user_id = str(data.get("user_id")).strip()
            clicked_item = str(data.get("clicked_item")).strip() if data.get("clicked_item") else None
            clicked_type = data.get("clicked_type")
            search_query = str(data.get("search_query")).strip() if data.get("search_query") else None

        else:  # GET request 
            user_id = str(request.args.get("user_id", "")).strip()
            clicked_item = str(request.args.get("clicked_item", "")).strip() or None
            clicked_type = request.args.get("clicked_type")
            search_query = str(request.args.get("search_query", "")).strip() or None

            if not user_id:
                return jsonify({"error": "Missing user_id in query parameters"}), 400

        products_rec, articles_rec = recommend_for_user(
            user_id=user_id,
            clicked_item=clicked_item,
            clicked_type=clicked_type,
            search_query=search_query
        )

        if not products_rec and not articles_rec:
            return jsonify({
                "user_id": user_id,
                "products": [],
                "articles": [],
                "message": "No recommendations found for this user/item/query"
            })

        return jsonify({
            "user_id": user_id,
            "products": products_rec,
            "articles": articles_rec,
            "message": "Recommendations fetched successfully"
        })

    except Exception as e:
        logging.error(f"API recommend failed: {e}\n{traceback.format_exc()}")
        return jsonify({"error": "Failed to fetch recommendations"}), 500



if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
