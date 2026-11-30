"""
Train an explainable bot/fake-account classifier for X (Twitter) AND
Instagram, aligned with the project abstract's three feature domains:

  1. Account metadata      -> profile completeness, username patterns, age
  2. Posting behavior       -> post/tweet frequency
  3. Network graph features -> follower/following ratios PLUS genuine graph
                                metrics (clustering coefficient, centrality)
                                computed over a constructed account-similarity
                                graph (see note below).

Two model families are trained and compared per platform (per the abstract's
"ensemble models e.g., XGBoost"): Random Forest and XGBoost. Whichever gets
the higher held-out ROC AUC is saved as model_<platform>.pkl and used by
app.py. SHAP TreeExplainer works on either, so app.py doesn't need to know
which one won.

--- Why a *constructed similarity graph* instead of the real follow-graph ---
The abstract's "network graph" language (clustering, centrality) properly
refers to metrics computed over the account's real follower/friend graph.
Collecting that graph at scale requires paid, scaled API access this project
doesn't have for either platform (see README limitations). As a substitute
this project builds a k-nearest-neighbor graph connecting accounts with
similar follower/friend/behavioral profiles, and computes standard graph
metrics (clustering coefficient, degree centrality, closeness centrality) on
THAT graph, plus a "neighbor bot-rate" feature (fraction of an account's
nearest behavioral neighbors that are labeled bot/fake in the training data -
a simple form of label propagation over the similarity graph). This is a
structural proxy, not a true social-graph embedding - state that plainly in
the report.

Datasets:
  - X/Twitter:  data/train.csv               (2,797 labeled accounts,
                jubins/MachineLearning-Detecting-Twitter-Bots)
  - Instagram:  data/instagram_train.csv      (10,000 real labeled accounts
                plus 300 synthetic verified-account augmentation rows; see
                data/convert_real_instagram_dataset.py and
                data/augment_verified_celebrities.py.)

Usage:
    python train_model.py x            # train/refresh the X model only
    python train_model.py instagram    # train/refresh the Instagram model only
    python train_model.py all          # train both (default if no arg given)
"""
import re
import sys
import json
import joblib
import numpy as np
import pandas as pd
from datetime import datetime
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
import networkx as nx

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

BOT_WORDS = re.compile(r"bot", re.IGNORECASE)
NUM_SUFFIX = re.compile(r"\d{2,}$")  # handles ending in many digits
GRAPH_K = 10  # neighbors per node in the similarity graph


# ============================================================
# Shared helpers
# ============================================================

def to_bool(v):
    if isinstance(v, str):
        return 1 if v.strip().strip('"').upper() == "TRUE" else 0
    return int(bool(v))


def parse_date(s):
    if not isinstance(s, str):
        return None
    s = s.strip().strip('"')
    fmts = ["%a %b %d %H:%M:%S %z %Y", "%m/%d/%Y %H:%M", "%m/%d/%Y", "%Y-%m-%d"]
    for f in fmts:
        try:
            return datetime.strptime(s, f)
        except ValueError:
            continue
    return None


def clean_str(s):
    if not isinstance(s, str):
        return ""
    return s.strip().strip('"')


def _age_days(created_series):
    now = datetime.now()

    def age(d):
        if d is None:
            return np.nan
        d = d.replace(tzinfo=None)
        return max((now - d).days, 1)

    out = created_series.apply(age)
    return out.fillna(out.median())


def _identity_features(out, screen_name, name, desc):
    out["screen_name_len"] = screen_name.str.len()
    out["name_len"] = name.str.len()
    out["desc_len"] = desc.str.len()
    out["has_description"] = (desc.str.len() > 0).astype(int)
    out["screen_name_has_bot_word"] = screen_name.apply(lambda s: 1 if BOT_WORDS.search(s) else 0)
    out["name_has_bot_word"] = name.apply(lambda s: 1 if BOT_WORDS.search(s) else 0)
    out["screen_name_num_suffix"] = screen_name.apply(lambda s: 1 if NUM_SUFFIX.search(s) else 0)
    out["screen_name_digit_ratio"] = screen_name.apply(
        lambda s: (sum(c.isdigit() for c in s) / len(s)) if len(s) else 0
    )
    return out


# ============================================================
# Platform: X / Twitter
# ============================================================

def engineer_features_x(df: pd.DataFrame) -> pd.DataFrame:
    """Account metadata + posting-behavior + graph-proxy-ratio features for X.
    (Graph clustering/centrality/neighbor-bot-rate are added separately by
    fit_graph_reference / app.py, since they need a fitted reference graph.)
    """
    out = pd.DataFrame(index=df.index)

    screen_name = df["screen_name"].apply(clean_str)
    name = df["name"].apply(clean_str)
    desc = df["description"].apply(clean_str)
    location = df["location"].apply(clean_str)
    url = df["url"].apply(clean_str)

    out["followers_count"] = pd.to_numeric(df["followers_count"], errors="coerce").fillna(0)
    out["friends_count"] = pd.to_numeric(df["friends_count"], errors="coerce").fillna(0)
    out["listed_count"] = pd.to_numeric(df["listed_count"], errors="coerce").fillna(0)
    out["favourites_count"] = pd.to_numeric(df["favourites_count"], errors="coerce").fillna(0)
    out["statuses_count"] = pd.to_numeric(df["statuses_count"], errors="coerce").fillna(0)

    out["verified"] = df["verified"].apply(to_bool)
    out["default_profile"] = df["default_profile"].apply(to_bool)
    out["default_profile_image"] = df["default_profile_image"].apply(to_bool)
    out["has_extended_profile"] = df["has_extended_profile"].apply(to_bool)

    created = df["created_at"].apply(parse_date)
    out["account_age_days"] = _age_days(created)

    out["tweets_per_day"] = out["statuses_count"] / out["account_age_days"]
    out["favourites_per_day"] = out["favourites_count"] / out["account_age_days"]

    out["follower_friend_ratio"] = out["followers_count"] / (out["friends_count"] + 1)
    out["friend_follower_ratio"] = out["friends_count"] / (out["followers_count"] + 1)
    out["followers_log"] = np.log1p(out["followers_count"])
    out["friends_log"] = np.log1p(out["friends_count"])
    out["listed_ratio"] = out["listed_count"] / (out["followers_count"] + 1)

    out = _identity_features(out, screen_name, name, desc)
    out["has_location"] = (location.str.len() > 0).astype(int)
    out["has_url"] = (url.str.len() > 0).astype(int)

    return out


GRAPH_COLS_X = [
    "followers_log", "friends_log", "follower_friend_ratio",
    "listed_ratio", "tweets_per_day", "favourites_per_day",
]


# ============================================================
# Platform: Instagram
# ============================================================

def engineer_features_instagram(df: pd.DataFrame) -> pd.DataFrame:
    """Account metadata + posting-behavior + graph-proxy-ratio features for
    Instagram. Mirrors engineer_features_x's shape/semantics as closely as
    Instagram's available fields allow, so the rest of the pipeline (graph
    construction, SHAP explanation, app.py plumbing) is shared code.

    Expected raw columns: screen_name, name, description, followers_count,
    friends_count, posts_count, verified, is_private, has_profile_pic,
    has_url, created_at, bot
    """
    out = pd.DataFrame(index=df.index)

    screen_name = df["screen_name"].apply(clean_str)
    name = df["name"].apply(clean_str)
    desc = df["description"].apply(clean_str)

    out["followers_count"] = pd.to_numeric(df["followers_count"], errors="coerce").fillna(0)
    out["friends_count"] = pd.to_numeric(df["friends_count"], errors="coerce").fillna(0)
    out["posts_count"] = pd.to_numeric(df["posts_count"], errors="coerce").fillna(0)

    out["verified"] = df["verified"].apply(to_bool)
    out["is_private"] = df["is_private"].apply(to_bool)
    out["has_profile_pic"] = df["has_profile_pic"].apply(to_bool)
    out["has_url"] = df["has_url"].apply(to_bool)

    created = df["created_at"].apply(parse_date)
    out["account_age_days"] = _age_days(created)

    out["posts_per_day"] = out["posts_count"] / out["account_age_days"]

    out["follower_friend_ratio"] = out["followers_count"] / (out["friends_count"] + 1)
    out["friend_follower_ratio"] = out["friends_count"] / (out["followers_count"] + 1)
    out["followers_log"] = np.log1p(out["followers_count"])
    out["friends_log"] = np.log1p(out["friends_count"])

    out = _identity_features(out, screen_name, name, desc)

    return out


GRAPH_COLS_IG = [
    "followers_log", "friends_log", "follower_friend_ratio", "posts_per_day",
]


# ============================================================
# Shared graph construction (works for either platform's feature frame)
# ============================================================

def fit_graph_reference(X: pd.DataFrame, y: np.ndarray, graph_cols: list, screen_names: list):
    """Build the k-NN account-similarity graph on the TRAINING data and
    compute clustering coefficient / centrality / neighbor-bot-rate for
    every training node. Returns the feature-augmented frame plus a
    'graph_reference' bundle that app.py uses to estimate the same features
    for a brand-new (unseen) account at inference time.
    """
    scaler = StandardScaler()
    Xg = scaler.fit_transform(X[graph_cols].values)

    nn = NearestNeighbors(n_neighbors=GRAPH_K + 1).fit(Xg)  # +1: includes self
    _, idx = nn.kneighbors(Xg)

    G = nx.Graph()
    G.add_nodes_from(range(len(X)))
    neighbor_bot_rate = np.zeros(len(X))
    for i, row in enumerate(idx):
        neighbors = [j for j in row if j != i][:GRAPH_K]
        for j in neighbors:
            G.add_edge(i, int(j))
        neighbor_bot_rate[i] = y[neighbors].mean() if neighbors else 0.0

    clustering = nx.clustering(G)
    degree_c = nx.degree_centrality(G)
    closeness_c = nx.closeness_centrality(G)

    n = len(X)
    graph_clustering_coef = np.array([clustering[i] for i in range(n)])
    graph_degree_centrality = np.array([degree_c[i] for i in range(n)])
    graph_closeness_centrality = np.array([closeness_c[i] for i in range(n)])

    X = X.copy()
    X["graph_clustering_coef"] = graph_clustering_coef
    X["graph_degree_centrality"] = graph_degree_centrality
    X["graph_closeness_centrality"] = graph_closeness_centrality
    X["graph_neighbor_bot_rate"] = neighbor_bot_rate

    # A NearestNeighbors fit WITHOUT self-matches, for scoring new accounts:
    # a new point queried against this index will never hit itself, so we
    # don't need the "+1 / exclude self" dance again at inference time.
    inference_nn = NearestNeighbors(n_neighbors=GRAPH_K).fit(Xg)

    graph_reference = {
        "scaler": scaler,
        "nn": inference_nn,
        "graph_cols": graph_cols,
        "graph_clustering_coef": graph_clustering_coef,
        "graph_degree_centrality": graph_degree_centrality,
        "graph_closeness_centrality": graph_closeness_centrality,
        "y_train": y,
        "screen_names": screen_names,
    }
    return X, graph_reference


PLATFORMS = {
    "x": {
        "raw_path": "data/train.csv",
        "engineer_fn": engineer_features_x,
        "graph_cols": GRAPH_COLS_X,
    },
    "instagram": {
        "raw_path": "data/instagram_train.csv",
        "engineer_fn": engineer_features_instagram,
        "graph_cols": GRAPH_COLS_IG,
    },
}


def train_platform(platform: str):
    cfg = PLATFORMS[platform]
    print(f"\n{'=' * 60}\nTraining platform: {platform}\n{'=' * 60}")

    df = pd.read_csv(cfg["raw_path"], engine="python", on_bad_lines="skip")
    df.columns = [c.strip() for c in df.columns]
    df["bot"] = pd.to_numeric(df["bot"], errors="coerce")
    df = df.dropna(subset=["bot"])
    df["bot"] = df["bot"].astype(int)
    df = df.reset_index(drop=True)

    X = cfg["engineer_fn"](df)
    y = df["bot"].values
    screen_names = df["screen_name"].apply(clean_str).tolist()

    X, graph_reference = fit_graph_reference(X, y, cfg["graph_cols"], screen_names)

    feature_names = list(X.columns)

    # Real median account_age_days from the TRAINING data, saved to
    # feature_meta_<platform>.json. app.py uses this as the neutral fallback
    # for a new account with an unknown/missing creation date, instead of
    # either a fixed fake date or leaving it at 0 (which reads to the model
    # as "brand new account" - itself a strong, wrong, bot-leaning signal).
    # This way "unknown" maps to whatever the model's own training
    # distribution treats as a typical, non-tell-tale age, not either
    # extreme.
    median_account_age_days = float(X["account_age_days"].median())

    X = X.fillna(0)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    candidates = {}

    rf = RandomForestClassifier(
        n_estimators=300, max_depth=12, min_samples_leaf=3,
        class_weight="balanced", random_state=42, n_jobs=-1,
    )
    rf.fit(X_train, y_train)
    candidates["random_forest"] = rf

    if HAS_XGB:
        neg, pos = np.bincount(y_train)
        xgb = XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.08,
            subsample=0.9, colsample_bytree=0.9,
            scale_pos_weight=neg / pos, eval_metric="logloss",
            random_state=42, n_jobs=-1,
        )
        xgb.fit(X_train, y_train)
        candidates["xgboost"] = xgb
    else:
        print("xgboost not installed - skipping XGBoost comparison, using Random Forest only")

    print(f"=== Model comparison for '{platform}' ===")
    best_name, best_model, best_auc = None, None, -1
    for name, model in candidates.items():
        preds = model.predict(X_test)
        proba = model.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, proba)
        print(f"\n--- {name} ---")
        print(classification_report(y_test, preds, target_names=["genuine", "bot/fake"]))
        print(f"ROC AUC: {auc:.4f}")
        if auc > best_auc:
            best_name, best_model, best_auc = name, model, auc

    print(f"\nSelected model for '{platform}': {best_name} (ROC AUC {best_auc:.4f})")

    joblib.dump(best_model, f"model_{platform}.pkl")
    joblib.dump(graph_reference, f"graph_reference_{platform}.pkl")
    with open(f"feature_meta_{platform}.json", "w") as f:
        json.dump({"feature_names": feature_names, "model_type": best_name,
                   "platform": platform, "test_roc_auc": round(best_auc, 4),
                   "median_account_age_days": round(median_account_age_days, 1)}, f, indent=2)

    print(f"Saved model_{platform}.pkl, graph_reference_{platform}.pkl, feature_meta_{platform}.json")
    importances = getattr(best_model, "feature_importances_", None)
    if importances is not None:
        print("Feature importances:")
        for name, imp in sorted(zip(feature_names, importances), key=lambda x: -x[1]):
            print(f"  {name:28s} {imp:.4f}")


def main():
    arg = sys.argv[1] if len(sys.argv) > 1 else "all"
    targets = list(PLATFORMS.keys()) if arg == "all" else [arg]
    for platform in targets:
        if platform not in PLATFORMS:
            print(f"Unknown platform '{platform}'. Choices: {list(PLATFORMS.keys()) + ['all']}")
            sys.exit(1)
        train_platform(platform)


if __name__ == "__main__":
    main()
