"""
XRay Bot Detector - Explainable AI bot/fake-account detection for
X (Twitter) AND Instagram, selectable per request.

Feature domains (see README / abstract):
  - account metadata, posting behavior     -> engineer_features_x() /
                                               engineer_features_instagram()
                                               in train_model.py
  - network graph features                 -> ratios computed directly, PLUS
                                               clustering coefficient / centrality /
                                               neighbor-bot-rate estimated against the
                                               training account-similarity graph
                                               (see graph_reference_<platform>.pkl,
                                               built by train_model.fit_graph_reference)

Explanations:
  - SHAP TreeExplainer for per-feature attribution (matches the abstract's
    "SHAP for feature-level attribution").
  - A graph-neighborhood explanation ("closest accounts in the network"),
    a lightweight, explicitly-labeled stand-in for GNNExplainer-style
    graph-level reasoning. NOTE: this is neighbor lookup over a constructed
    similarity graph, not a trained GNN + real GNNExplainer - be honest about
    that distinction in the report (see README limitations).

Every prediction route now takes a "platform" field ("x" or "instagram") and
dispatches to that platform's model/feature-engineering/graph bundle. Each
platform is trained independently (see train_model.py) since the two raw
schemas differ (tweets vs. posts, no listed_count/favourites on Instagram,
private/profile-pic instead of default_profile/default_profile_image, etc).

Ways to test a REAL account:
1. Manual mode (works everywhere, no API key): copy the stats visible on the
   account's profile page into the form.
2. Live mode (optional): X uses an X API v2 Bearer Token in X_BEARER_TOKEN.
   Instagram uses Meta Business Discovery with INSTAGRAM_ACCESS_TOKEN and
   INSTAGRAM_BUSINESS_ID, and only supports public Business/Creator accounts.
3. Batch CSV upload (either platform).

Run:
    pip install -r requirements.txt
    export X_BEARER_TOKEN="your_token"   # optional, for X live mode
    python app.py
Then open http://localhost:5000
"""
import os
import json
from functools import lru_cache
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import requests
from datetime import datetime, timedelta
from flask import Flask, render_template, request, jsonify

from train_model import engineer_features_x, engineer_features_instagram, parse_date

app = Flask(__name__)
PROJECT_DIR = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------
# Load both platforms' model bundles up front. Each bundle is fully
# self-contained (model, ordered feature list, graph reference, SHAP
# explainer) so predict_with_explanation() never has to special-case which
# platform it's running for beyond picking the right bundle + engineer_fn.
# ---------------------------------------------------------------------------

ENGINEER_FN = {
    "x": engineer_features_x,
    "instagram": engineer_features_instagram,
}


def load_metadata(platform: str) -> dict:
    with (PROJECT_DIR / f"feature_meta_{platform}.json").open(encoding="utf-8") as f:
        return json.load(f)


MODEL_METADATA = {
    platform: load_metadata(platform)
    for platform in ENGINEER_FN
}


@lru_cache(maxsize=2)
def load_bundle(platform: str) -> dict:
    model = joblib.load(PROJECT_DIR / f"model_{platform}.pkl")
    meta = MODEL_METADATA[platform]
    graph_ref = joblib.load(PROJECT_DIR / f"graph_reference_{platform}.pkl")
    import shap

    return {
        "model": model,
        "feature_names": meta["feature_names"],
        "model_type": meta.get("model_type", "unknown"),
        "graph_ref": graph_ref,
        "explainer": shap.TreeExplainer(model),
        # Real median account_age_days from training - used as the neutral
        # fallback for an unknown creation date (see build_raw_row_instagram).
        "median_account_age_days": meta.get("median_account_age_days", 365 * 2),
    }


X_BEARER_TOKEN = os.environ.get("X_BEARER_TOKEN", "").strip()

# Instagram live lookup uses Meta's official "Business Discovery" endpoint.
# Unlike X's live lookup, this does NOT support arbitrary/personal accounts -
# Instagram has no public API for that. Business Discovery only returns
# public metadata for OTHER Instagram *professional* (Business/Creator)
# accounts, and the request has to be made through YOUR OWN connected
# Instagram professional account + a valid access token (instagram_business_basic
# scope). See README for setup. That's a real, documented, ToS-compliant
# capability - just a narrower one than X's "any handle" lookup.
INSTAGRAM_ACCESS_TOKEN = os.environ.get("INSTAGRAM_ACCESS_TOKEN", "").strip()
INSTAGRAM_BUSINESS_ID = os.environ.get("INSTAGRAM_BUSINESS_ID", "").strip()
INSTAGRAM_LIVE_ENABLED = bool(INSTAGRAM_ACCESS_TOKEN and INSTAGRAM_BUSINESS_ID)

# Human-readable descriptions used to build plain-English explanations.
# Merged across platforms - each platform's feature list only pulls the
# keys it actually has, so one shared dict is simplest to maintain.
FEATURE_LABEL = {
    # shared / near-identical across platforms
    "account_age_days": "account age",
    "friends_count": "number of accounts followed",
    "friends_log": "following count (log-scaled)",
    "follower_friend_ratio": "follower-to-following ratio",
    "friend_follower_ratio": "following-to-follower ratio",
    "followers_count": "follower count",
    "followers_log": "follower count (log-scaled)",
    "verified": "verified status",
    "desc_len": "bio length",
    "name_len": "display name length",
    "screen_name_len": "username length",
    "screen_name_has_bot_word": "the word 'bot' in username",
    "name_has_bot_word": "the word 'bot' in display name",
    "screen_name_digit_ratio": "proportion of digits in username",
    "screen_name_num_suffix": "username ending in a long digit run",
    "has_url": "external link in bio",
    "has_description": "bio present",
    "graph_clustering_coef": "clustering within its account-similarity neighborhood",
    "graph_degree_centrality": "network centrality (degree)",
    "graph_closeness_centrality": "network centrality (closeness)",
    "graph_neighbor_bot_rate": "share of behaviorally-similar accounts that are bots/fake",
    # X-specific
    "favourites_count": "total likes given",
    "favourites_per_day": "likes given per day",
    "listed_count": "number of lists the account appears on",
    "tweets_per_day": "posting frequency (tweets/day)",
    "statuses_count": "total tweet count",
    "listed_ratio": "list-to-follower ratio",
    "default_profile": "using default (unedited) profile theme",
    "has_location": "location field filled in",
    "has_extended_profile": "extended profile data present",
    "default_profile_image": "using the default egg/silhouette avatar",
    # Instagram-specific
    "posts_count": "total post count",
    "posts_per_day": "posting frequency (posts/day)",
    "is_private": "private account",
    "has_profile_pic": "profile picture present",
}


def build_raw_row_x(payload: dict) -> pd.DataFrame:
    """Map a simple metadata payload into the raw columns engineer_features_x expects."""
    created_at = payload.get("created_at")
    try:
        d = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
        created_fmt = d.strftime("%a %b %d %H:%M:%S +0000 %Y")
    except Exception:
        created_fmt = "Mon Jan 01 00:00:00 +0000 2020"

    row = {
        "screen_name": payload.get("username", ""),
        "name": payload.get("display_name", ""),
        "description": payload.get("bio", ""),
        "location": payload.get("location", ""),
        "url": payload.get("website", ""),
        "followers_count": payload.get("followers_count", 0),
        "friends_count": payload.get("following_count", 0),
        "listed_count": payload.get("listed_count", 0),
        "favourites_count": payload.get("likes_count", 0),
        "statuses_count": payload.get("tweet_count", 0),
        "verified": "TRUE" if payload.get("verified") else "FALSE",
        "default_profile": "TRUE" if payload.get("default_profile") else "FALSE",
        "default_profile_image": "TRUE" if payload.get("default_profile_image") else "FALSE",
        "has_extended_profile": "FALSE",
        "created_at": created_fmt,
    }
    return pd.DataFrame([row])


def build_raw_row_instagram(payload: dict) -> pd.DataFrame:
    """Map a simple metadata payload into the raw columns
    engineer_features_instagram expects.

    created_at: if the caller doesn't have this (e.g. Instagram's Business
    Discovery API never returns it, or a Manual Check left it blank), we
    fall back to a date that makes the account the training data's median
    age. This is a deliberately neutral choice: not a specific fabricated
    date pretending to be real, and not 0/unknown either, since
    an age of 0 (or a downstream posts_per_day of 0 caused by dividing by
    an unknown age) reads to the model as "brand new/dormant account" -
    itself a strong, misleading bot signal. Falling back to the training
    set's own median age means "unknown" doesn't quietly become either
    extreme.
    """
    raw_created = payload.get("created_at") or payload.get("join_date")
    created_fmt = None
    if raw_created:
        try:
            d = datetime.fromisoformat(str(raw_created).replace("Z", "+00:00"))
            created_fmt = d.strftime("%Y-%m-%d")
        except Exception:
            created_fmt = None  # unparseable -> treated as unknown below

    if created_fmt is None:
        median_days = load_bundle("instagram")["median_account_age_days"]
        created_fmt = (datetime.now() - timedelta(days=median_days)).strftime("%Y-%m-%d")

    row = {
        "screen_name": payload.get("username", ""),
        "name": payload.get("display_name", "") or payload.get("full_name", ""),
        "description": payload.get("bio", ""),
        "followers_count": payload.get("followers_count", 0),
        "friends_count": payload.get("following_count", 0),
        "posts_count": payload.get("posts_count", 0),
        "verified": "TRUE" if payload.get("verified") else "FALSE",
        "is_private": "TRUE" if payload.get("is_private") else "FALSE",
        "has_profile_pic": "TRUE" if payload.get("has_profile_pic") else "FALSE",
        "has_url": "TRUE" if payload.get("has_url") else "FALSE",
        "created_at": created_fmt,
    }
    return pd.DataFrame([row])


BUILD_RAW_ROW = {
    "x": build_raw_row_x,
    "instagram": build_raw_row_instagram,
}


def add_graph_features(X: pd.DataFrame, graph_ref: dict):
    """Estimate clustering coefficient / centrality / neighbor-bot-rate for
    NEW (unseen) accounts by finding their nearest neighbors in the training
    account-similarity graph and averaging those neighbors' precomputed
    graph metrics. This is an inductive proxy - it doesn't rebuild the whole
    graph per request, which would be too slow for interactive use.
    """
    Xg = graph_ref["scaler"].transform(
        X[graph_ref["graph_cols"]].fillna(0).values
    )
    # graph_ref["nn"] was already fit with n_neighbors=GRAPH_K at training
    # time, so calling kneighbors() with no override reuses that same k.
    _, idx = graph_ref["nn"].kneighbors(Xg)

    X = X.copy()
    X["graph_clustering_coef"] = graph_ref["graph_clustering_coef"][idx].mean(axis=1)
    X["graph_degree_centrality"] = graph_ref["graph_degree_centrality"][idx].mean(axis=1)
    X["graph_closeness_centrality"] = graph_ref["graph_closeness_centrality"][idx].mean(axis=1)
    X["graph_neighbor_bot_rate"] = graph_ref["y_train"][idx].mean(axis=1)
    return X, idx


def neighbor_accounts_summary(idx_row, graph_ref, top_n=5):
    """Turn nearest-neighbor indices into a small graph-neighborhood readout."""
    names = graph_ref["screen_names"]
    labels = graph_ref["y_train"]
    neighbors = []
    for j in idx_row[:top_n]:
        neighbors.append({
            "screen_name": names[j] if names and j < len(names) else f"account_{j}",
            "label": "bot" if labels[j] == 1 else "human",
        })
    bot_rate = float(labels[idx_row].mean())
    return {"neighbors": neighbors, "neighbor_bot_rate": round(bot_rate * 100, 1)}


def explain(feature_row: pd.Series, feature_names, contributions: np.ndarray, top_n=6):
    """Turn raw feature contributions into plain-English explanation bullets."""
    order = np.argsort(-np.abs(contributions))[:top_n]
    bullets = []
    for i in order:
        fname = feature_names[i]
        val = feature_row[fname]
        contrib = contributions[i]
        direction = "toward BOT" if contrib > 0 else "toward HUMAN"
        label = FEATURE_LABEL.get(fname, fname)
        bullets.append({
            "feature": label,
            "value": round(float(val), 2) if isinstance(val, (int, float, np.floating)) else val,
            "direction": direction,
            "weight": round(float(abs(contrib)), 4),
        })
    return bullets


def predict_many_with_explanation(raw_df: pd.DataFrame, platform: str):
    bundle = load_bundle(platform)
    engineer_fn = ENGINEER_FN[platform]
    graph_ref = bundle["graph_ref"]
    feature_names = bundle["feature_names"]

    X = engineer_fn(raw_df)
    invalid_dates = raw_df["created_at"].apply(parse_date).isna()
    if invalid_dates.any():
        X.loc[invalid_dates, "account_age_days"] = 0
        for rate_feature in ("tweets_per_day", "favourites_per_day", "posts_per_day"):
            if rate_feature in X:
                X.loc[invalid_dates, rate_feature] = 0
    X = X.fillna(0)
    X, nn_idx = add_graph_features(X, graph_ref)
    X = X.reindex(columns=feature_names, fill_value=0).fillna(0)

    bot_probabilities = bundle["model"].predict_proba(X)[:, 1]

    # SHAP TreeExplainer gives per-feature, per-sample contributions toward the
    # "bot" class - properly scaled, unlike a raw (importance * deviation)
    # heuristic. Works for both Random Forest and XGBoost (see model_type).
    sv = bundle["explainer"].shap_values(X)
    if isinstance(sv, list):
        contributions = np.asarray(sv[1])  # class index 1 = bot/fake
    else:
        arr = np.array(sv)
        contributions = arr[:, :, 1] if arr.ndim == 3 else arr

    results = []
    for i, bot_prob in enumerate(bot_probabilities):
        feature_row = X.iloc[i]
        # Keep "BOT" in positive verdicts for the frontend's shared
        # classification/coloring logic across both platforms.
        verdict = "BOT / FAKE ACCOUNT" if bot_prob >= 0.5 else "LIKELY GENUINE"
        results.append({
            "platform": platform,
            "bot_probability": round(float(bot_prob) * 100, 1),
            "human_probability": round((1 - float(bot_prob)) * 100, 1),
            "verdict": verdict,
            "model_type": bundle["model_type"],
            "explanation": explain(feature_row, feature_names, contributions[i]),
            "graph_neighborhood": neighbor_accounts_summary(nn_idx[i], graph_ref),
            "features": {
                k: (round(float(v), 2) if isinstance(v, (int, float, np.floating)) else v)
                for k, v in feature_row.to_dict().items()
            },
        })
    return results


def predict_with_explanation(raw_df: pd.DataFrame, platform: str):
    return predict_many_with_explanation(raw_df, platform)[0]


def get_platform(payload: dict) -> str:
    platform = (payload.get("platform") or "x").strip().lower()
    if platform not in ENGINEER_FN:
        platform = "x"
    return platform


@app.route("/")
def index():
    return render_template(
        "index.html",
        live_mode=bool(X_BEARER_TOKEN),
        live_mode_instagram=INSTAGRAM_LIVE_ENABLED,
        model_type_x=MODEL_METADATA["x"].get("model_type", "unknown"),
        model_type_instagram=MODEL_METADATA["instagram"].get("model_type", "unknown"),
    )


@app.route("/api/predict_manual", methods=["POST"])
def predict_manual():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Request body must be a valid JSON object."}), 400
    platform = get_platform(payload)
    raw_df = BUILD_RAW_ROW[platform](payload)
    result = predict_with_explanation(raw_df, platform)
    result["source"] = "manual"
    result["username"] = payload.get("username", "")
    return jsonify(result)


@app.route("/api/predict_live", methods=["POST"])
def predict_live():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Request body must be a valid JSON object."}), 400
    platform = get_platform(payload)
    if platform == "instagram":
        return predict_live_instagram(payload)
    return predict_live_x(payload)


def predict_live_x(payload: dict):
    if not X_BEARER_TOKEN:
        return jsonify({"error": "Live mode disabled: no X_BEARER_TOKEN set on the server."}), 400

    username = payload.get("username", "").lstrip("@").strip()
    if not username:
        return jsonify({"error": "Provide a username."}), 400

    url = f"https://api.x.com/2/users/by/username/{username}"
    params = {"user.fields": "created_at,public_metrics,verified,description,location,url,profile_image_url"}
    headers = {"Authorization": f"Bearer {X_BEARER_TOKEN}"}
    try:
        r = requests.get(url, params=params, headers=headers, timeout=10)
        r.raise_for_status()
        data = r.json().get("data")
        if not data:
            return jsonify({"error": "Account not found."}), 404
    except requests.RequestException as e:
        return jsonify({"error": f"X API request failed: {e}"}), 502

    m = data.get("public_metrics", {})
    mapped = {
        "username": data.get("username"),
        "display_name": data.get("name"),
        "bio": data.get("description", ""),
        "location": data.get("location", ""),
        "website": data.get("url", ""),
        "followers_count": m.get("followers_count", 0),
        "following_count": m.get("following_count", 0),
        "listed_count": m.get("listed_count", 0),
        "likes_count": m.get("like_count", 0),
        "tweet_count": m.get("tweet_count", 0),
        "verified": data.get("verified", False),
        "created_at": data.get("created_at"),
        "default_profile_image": "default_profile_images" in (data.get("profile_image_url") or ""),
        "profile_picture_url": data.get("profile_image_url"),  # for display only - not a model feature
    }
    raw_df = build_raw_row_x(mapped)
    result = predict_with_explanation(raw_df, "x")
    result["source"] = "live_api"
    result["username"] = mapped["username"]
    result["fetched_profile"] = mapped
    return jsonify(result)


def predict_live_instagram(payload: dict):
    """Look up a public Instagram *professional* (Business/Creator) account's
    metadata via Meta's Business Discovery endpoint. This is NOT an
    arbitrary-account lookup like X's: it only works for other Business/
    Creator accounts (not personal accounts), and it requires YOUR OWN
    connected Instagram professional account + access token to make the
    call. Set INSTAGRAM_ACCESS_TOKEN and INSTAGRAM_BUSINESS_ID (your own
    account's IG user id) as env vars - see README for the one-time setup.

    Fields Business Discovery does NOT expose (Instagram's API has no
    equivalent, for any account): account creation date, verified-badge
    status, private/public flag. Those are filled with reasonable defaults
    below and this is flagged back to the caller.
    """
    if not INSTAGRAM_LIVE_ENABLED:
        return jsonify({
            "error": (
                "Instagram live lookup isn't configured on this server. "
                "It requires INSTAGRAM_ACCESS_TOKEN and INSTAGRAM_BUSINESS_ID "
                "(your own connected Instagram professional account's ID) - "
                "see the README's 'Instagram live lookup setup' section. "
                "Until then, use Manual Check or Batch CSV for Instagram."
            )
        }), 400

    # Instagram handles are lowercase; Business Discovery can reject mixed case.
    username = payload.get("username", "").strip().lstrip("@").strip().lower()
    if not username:
        return jsonify({"error": "Provide a username."}), 400

    url = f"https://graph.facebook.com/v21.0/{INSTAGRAM_BUSINESS_ID}"
    fields = (
        f"business_discovery.username({username})"
        "{username,name,biography,website,followers_count,follows_count,"
        "media_count,profile_picture_url}"
    )
    params = {"fields": fields, "access_token": INSTAGRAM_ACCESS_TOKEN}
    try:
        r = requests.get(url, params=params, timeout=10)
        if not r.ok:
            # Surface Meta's real error message instead of a bare "400 Bad Request".
            try:
                err = r.json().get("error", {})
            except ValueError:
                err = {}
            msg = err.get("error_user_msg") or err.get("message") or r.text[:200]
            if err.get("error_subcode") == 2207013 or "cannot be found" in msg:
                msg += (" (It may not exist, or may be a personal/private account - "
                        "Business Discovery only sees public Business/Creator accounts.)")
            return jsonify({"error": f"Instagram: {msg}"}), 404 if r.status_code == 400 else 502
        data = r.json().get("business_discovery")
        if not data:
            return jsonify({
                "error": (
                    "Account not found via Business Discovery. This usually means "
                    "the account is personal (not Business/Creator) rather than "
                    "nonexistent - Business Discovery only sees professional accounts. "
                    "Use Manual Check for personal accounts."
                )
            }), 404
    except requests.RequestException as e:
        return jsonify({"error": f"Instagram Graph API request failed: {e}"}), 502

    mapped = {
        "username": data.get("username", username),
        "display_name": data.get("name", ""),
        "bio": data.get("biography", ""),
        "followers_count": data.get("followers_count", 0),
        "following_count": data.get("follows_count", 0),
        "posts_count": data.get("media_count", 0),
        "has_url": bool(data.get("website")),
        "has_profile_pic": bool(data.get("profile_picture_url")),
        "profile_picture_url": data.get("profile_picture_url"),  # for display only - not a model feature
        # Not exposed by Business Discovery for any account. verified/
        # is_private default False; created_at stays None going into
        # build_raw_row_instagram(), which substitutes the training set's
        # median account age (a neutral estimate) rather than a specific
        # fabricated date or an unknown-age-reads-as-brand-new 0.
        "verified": False,
        "is_private": False,
        "created_at": None,
    }
    raw_df = build_raw_row_instagram(mapped)
    result = predict_with_explanation(raw_df, "instagram")
    result["source"] = "live_api"
    result["username"] = mapped["username"]
    result["fetched_profile"] = mapped

    # created_at is genuinely unavailable via Business Discovery. Rather than
    # report it as missing (which used to mean the model got an implicit 0 -
    # "brand new account", itself a strong bot signal), build_raw_row_instagram
    # substitutes the training set's median account age. Surface that
    # estimate explicitly here so it's clear it's a neutral placeholder, not
    # a real measured value.
    median_age = round(load_bundle("instagram")["median_account_age_days"])
    result["live_lookup_defaults"] = {
        "verified": False,
        "is_private": False,
        "created_at": raw_df["created_at"].iloc[0],
        "account_age_days": median_age,
        "account_age_is_estimate": True,
    }
    result["live_lookup_caveat"] = (
        "Instagram's API doesn't expose account creation date, verified "
        "status, or private/public flag for Business Discovery lookups. "
        f"verified and is_private were defaulted to False. Account age "
        f"could not be determined, so it was set to {median_age} days "
        "(the training data's median) as a neutral estimate, rather than "
        "guessing a specific date or letting it read as a brand-new "
        "account. Use Manual Check with the real values filled in for a "
        "more complete verdict."
    )
    return jsonify(result)


@app.route("/api/predict_batch", methods=["POST"])
def predict_batch():
    """Upload a CSV with the same columns as data/train.csv (X) or
    data/instagram_train.csv (Instagram) - no label column needed.
    Pass ?platform=x or ?platform=instagram (form field 'platform' also
    accepted) to pick which model/schema to use.

    Returns a full per-account explanation (SHAP bullets, graph neighborhood,
    feature values - same shape as /api/predict_manual) for every row, so the
    frontend can show a detailed breakdown when a scanned row is clicked,
    without a second round-trip to the server.
    """
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded."}), 400
    platform = (request.form.get("platform") or request.args.get("platform") or "x").strip().lower()
    if platform not in ENGINEER_FN:
        platform = "x"

    f = request.files["file"]
    try:
        df = pd.read_csv(f, engine="python", on_bad_lines="skip")
        df.columns = [c.strip() for c in df.columns]

        try:
            details = predict_many_with_explanation(df, platform)
        except Exception:
            # Keep malformed rows isolated while using the faster vectorized
            # path for normal uploads.
            details = []
            for i in range(len(df)):
                row_df = df.iloc[[i]].reset_index(drop=True)
                try:
                    details.append(predict_with_explanation(row_df, platform))
                except Exception as row_err:
                    details.append({
                        "error": str(row_err),
                        "verdict": "ERROR",
                        "bot_probability": None,
                        "bot_probability_%": None,
                    })

        results = []
        for i, detail in enumerate(details):
            screen_name = clean_screen_name(df.iloc[[i]], i)
            detail["screen_name"] = screen_name
            detail["username"] = screen_name
            if "error" not in detail:
                detail["source"] = "batch"
                detail["bot_probability_%"] = detail["bot_probability"]  # back-compat key for the table
            results.append(detail)

        return jsonify({"results": results, "platform": platform})
    except Exception as e:
        return jsonify({"error": str(e)}), 400


def clean_screen_name(row_df, i):
    try:
        val = row_df["screen_name"].iloc[0]
        val = str(val).strip().strip('"')
        return val if val and val.lower() != "nan" else f"account_{i}"
    except Exception:
        return f"account_{i}"


if __name__ == "__main__":
    app.run(debug=False, port=5000)