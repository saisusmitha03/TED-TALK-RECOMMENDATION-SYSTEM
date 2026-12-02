"""
TED Talks Recommendation System - Streamlit application (Task 11)

Pages:
  1. Home                 - hero, stats, model performance, steps, topic chart, popular talks
  2. Similar to a Talk    - pick / quick-pick a talk, get content-based matches
  3. Personal Picks       - interests or ratings -> content, collaborative, hybrid or compare
  4. How It Works         - models explained, Task 10 results, limitations

Note: the user-interaction data is SIMULATED (created in Task 7).
"""

import random
import re
from collections import Counter
from html import escape, unescape
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ----------------------------------------------------------------------------
# Basic settings
# ----------------------------------------------------------------------------
st.set_page_config(page_title="TED Talks Recommender", page_icon="🎤", layout="wide")

BASE_DIR = Path(__file__).resolve().parent
TALKS_FILE = "data/processed/ted_talks_cleaned.csv"
INTERACTIONS_FILE = "data/interaction/user_interactions.csv"

AUTHOR = "Mutyala Sai Susmitha"                          # shown in the footer
PROJECT_LINE = "Infosys Springboard Internship Project"  # shown in the footer

# Final configuration chosen in Task 10
LIKE_THRESHOLD = 4          # a rating of 4 or more counts as "I liked this talk"
NEIGHBOURS = 10             # how many similar users we listen to
DEFAULT_HYBRID_WEIGHT = 0.4 # share given to collaborative filtering (content gets 0.6)


def _row(model, short, p, r, h, **flags):
    return {"model": model, "short": short, "p": p, "r": r, "h": h, **flags}


# Task 10 final confirmation results (fresh splits)
RESULTS = {
    5: [
        _row("Hybrid (40% collaborative + 60% content)", "Hybrid", 0.272, 0.679, 0.916, best=True),
        _row("Content-based", "Content-based", 0.255, 0.639, 0.853),
        _row("Collaborative", "Collaborative", 0.204, 0.511, 0.811),
        _row("Random (baseline)", "Random", 0.111, 0.277, 0.488, base=True),
        _row("Popularity (baseline)", "Popularity", 0.076, 0.191, 0.372, base=True),
    ],
    3: [
        _row("Hybrid (40% collaborative + 60% content)", "Hybrid", 0.345, 0.518, 0.793, best=True),
        _row("Content-based", "Content-based", 0.327, 0.491, 0.765),
        _row("Collaborative", "Collaborative", 0.226, 0.339, 0.618),
        _row("Random (baseline)", "Random", 0.117, 0.175, 0.330, base=True),
        _row("Popularity (baseline)", "Popularity", 0.067, 0.100, 0.200, base=True),
    ],
}

# Task 10 weight experiment (tuning splits, K = 5)
WEIGHT_SWEEP = pd.DataFrame({
    "Collaborative weight": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
    "Precision@5": [0.239, 0.238, 0.250, 0.251, 0.258, 0.254, 0.239, 0.228, 0.214, 0.201, 0.185],
    "Recall@5": [0.598, 0.595, 0.625, 0.626, 0.644, 0.635, 0.596, 0.570, 0.535, 0.502, 0.461],
})

PAGE_HOME = "🏠 Home"
PAGE_SIMILAR = "🔎 Similar to a Talk"
PAGE_PICKS = "🎯 Personal Picks"
PAGE_ABOUT = "ℹ️ How It Works"
PAGES = [PAGE_HOME, PAGE_SIMILAR, PAGE_PICKS, PAGE_ABOUT]

MODE_HELP = {
    "hybrid": "Asks both models and blends their answers (40% similar viewers, 60% talk content).",
    "content": "Looks at what the talks are about and finds more of the same flavour.",
    "collab": "Finds viewers whose taste matches yours and borrows their favourites.",
    "compare": "Shows all three models next to each other so you can see how they differ.",
}

# nicer spellings for a few topic names
TOPIC_NAMES = {
    "tedx": "TEDx", "ted-ed": "TED-Ed", "ted": "TED", "ai": "AI", "tedmed": "TEDMED",
    "ted fellows": "TED Fellows", "ted membership": "TED Membership",
    "tedyouth": "TEDYouth", "tedwomen": "TEDWomen", "ted prize": "TED Prize",
    "ted residency": "TED Residency", "ted connects": "TED Connects",
}

# These tags describe the TED event or format, not what the talk is about
FORMAT_TAGS = {"tedx", "ted-ed", "ted", "tedmed", "ted fellows", "ted membership",
               "tedyouth", "tedwomen", "ted prize", "ted residency", "ted connects"}

# ----------------------------------------------------------------------------
# Look and feel (all the styling lives here)
# ----------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700;800&display=swap');

    .stApp {background: linear-gradient(180deg, #fff3f0 0%, #ffffff 35%, #fff7f5 100%);}
    [data-testid="stSidebar"] {background: linear-gradient(180deg, #ffe6e1 0%, #fff8f6 100%);
                               border-right: 1px solid #ffd5cd;}
    .block-container {padding-top: 2rem; max-width: 1180px;}
    footer {visibility: hidden;}
    .stDeployButton {display: none;}
    [data-testid="stHeaderActionElements"] {display: none !important;}

    .hero, .pagehead, .stat, .feat, .tcard, .picked, .tchart, .flow span, .brand, .footer,
    .stApp h1, .stApp h2, .stApp h3, .stApp h4 {font-family: 'Poppins', sans-serif;}

    @keyframes flow {0% {background-position: 0% 50%;} 50% {background-position: 100% 50%;}
                     100% {background-position: 0% 50%;}}
    @keyframes rise {from {opacity: 0; transform: translateY(16px);}
                     to {opacity: 1; transform: translateY(0);}}
    @keyframes grow {from {transform: scaleX(0);} to {transform: scaleX(1);}}

    .stButton > button {width: 100%; border-radius: 12px; font-weight: 600;
                        transition: transform .15s, box-shadow .15s;}
    .stButton > button:hover {transform: translateY(-2px); box-shadow: 0 8px 18px rgba(230,43,30,.22);}
    .stButton > button[kind="primary"],
    .stButton > button[data-testid="stBaseButton-primary"] {background: #E62B1E; border-color: #E62B1E; color: #fff;}

    .brand {font-size: 1.2rem; font-weight: 800; color: #E62B1E; margin: .2rem 0 1rem 0;
            white-space: nowrap;}
    .brand span {color: #777; font-weight: 500;}

    .hero {background: linear-gradient(120deg, #E62B1E, #b3170f, #6b0f0a, #E62B1E);
           background-size: 300% 300%; animation: flow 12s ease infinite;
           padding: 2.8rem 2.5rem; border-radius: 24px; color: #fff; margin-bottom: 1.4rem;
           box-shadow: 0 16px 40px rgba(230,43,30,.35); position: relative; overflow: hidden;}
    .hero:after {content: ""; position: absolute; right: -70px; top: -70px; width: 260px;
                 height: 260px; border-radius: 50%; background: rgba(255,255,255,.08);}
    .hero:before {content: ""; position: absolute; left: -60px; bottom: -100px; width: 230px;
                  height: 230px; border-radius: 50%; background: rgba(255,255,255,.06);}
    .hero .badge {display: inline-block; background: rgba(255,255,255,.2); padding: .3rem .9rem;
                  border-radius: 999px; font-size: .78rem; letter-spacing: .05em;
                  margin-bottom: 1rem;}
    .hero .htitle {color: #fff; font-size: 2.4rem; font-weight: 800; margin: 0 0 .6rem 0;
                   line-height: 1.2;}
    .hero p {font-size: 1.1rem; margin: 0; opacity: .96; max-width: 46rem; line-height: 1.6;}

    .pagehead {background: linear-gradient(120deg, #E62B1E, #a81b11); color: #fff;
               padding: 1.6rem 2rem; border-radius: 20px; margin-bottom: 1.2rem;
               box-shadow: 0 10px 28px rgba(230,43,30,.28); animation: rise .5s ease both;}
    .pagehead .ptitle {color: #fff; margin: 0; font-size: 1.8rem; font-weight: 700;}
    .pagehead p {margin: .3rem 0 0 0; opacity: .95;}

    .stat {background: #fff; border-radius: 18px; padding: 1.1rem 1.3rem; border: 1px solid #f1d8d3;
           border-top: 5px solid #E62B1E; box-shadow: 0 6px 18px rgba(0,0,0,.07);
           animation: rise .6s ease both;}
    .stat .ico {font-size: 1.4rem;}
    .stat .num {font-size: 2.1rem; font-weight: 800; color: #E62B1E; line-height: 1.1;}
    .stat .lbl {font-size: .85rem; color: #666; margin-top: .3rem;}

    .steps {display: grid; grid-template-columns: repeat(3, 1fr); gap: 1rem; margin: .3rem 0 1.4rem 0;}
    .step {background: #fff; color: #222; border-radius: 18px; padding: 1.2rem 1.3rem;
           border: 1px solid #f1d8d3; box-shadow: 0 6px 18px rgba(0,0,0,.06);
           animation: rise .7s ease both; font-family: 'Poppins', sans-serif;}
    .step .snum {width: 38px; height: 38px; border-radius: 50%; color: #fff; font-weight: 700;
                 background: linear-gradient(135deg, #ff8a5c, #E62B1E); margin-bottom: .6rem;
                 display: flex; align-items: center; justify-content: center;}
    .step .stitle {font-weight: 700; font-size: 1.05rem; margin-bottom: .2rem;}
    .step p {margin: 0; color: #555; font-size: .9rem; line-height: 1.5;}
    @media (max-width: 700px) {.steps {grid-template-columns: 1fr;}}

    .feat {background: #fff; color: #222; border-radius: 18px; padding: 1.3rem 1.4rem;
           border: 1px solid #f1d8d3; box-shadow: 0 6px 18px rgba(0,0,0,.07); min-height: 160px;
           margin-bottom: .6rem; transition: transform .25s, box-shadow .25s;
           animation: rise .7s ease both;}
    .feat:hover {transform: translateY(-5px); box-shadow: 0 14px 30px rgba(0,0,0,.14);}
    .feat .ico {font-size: 2rem;}
    .feat .ftitle {margin: .4rem 0 .4rem 0; font-size: 1.1rem; font-weight: 700; color: #1a1a1a;}
    .feat p {margin: 0; color: #555; font-size: .92rem; line-height: 1.55;}

    .fact {background: linear-gradient(135deg, #ffffff, #fff1ee); color: #222; border: 1px solid #f6d3cc;
           border-left: 5px solid #E62B1E; border-radius: 16px; padding: 1rem 1.2rem;
           margin-bottom: .8rem; box-shadow: 0 6px 16px rgba(0,0,0,.05);
           font-family: 'Poppins', sans-serif;}
    .fact .fk {font-size: .72rem; letter-spacing: .06em; color: #b3170f; font-weight: 600;}
    .fact .fv {font-size: 1.15rem; font-weight: 700; margin: .15rem 0; line-height: 1.3;}
    .fact .fs {font-size: .85rem; color: #666;}

    .tcard {display: flex; gap: 1rem; background: #fff; color: #222; border-radius: 18px;
            padding: 1.2rem 1.4rem; margin-bottom: 1rem; border: 1px solid #eee;
            border-left: 6px solid #E62B1E; box-shadow: 0 6px 18px rgba(0,0,0,.07);
            transition: transform .2s, box-shadow .2s; animation: rise .5s ease both;}
    .tcard:hover {transform: translateY(-4px); box-shadow: 0 14px 30px rgba(0,0,0,.15);}
    .tcard .rank {flex: 0 0 44px; height: 44px; border-radius: 50%; background: #E62B1E;
                  color: #fff; display: flex; align-items: center; justify-content: center;
                  font-weight: 700;}
    .tcard .body {flex: 1; min-width: 0;}
    .tcard .ttitle {margin: 0 0 .3rem 0; font-size: 1.15rem; font-weight: 700; line-height: 1.35;}
    .tcard .ttitle a {color: #1a1a1a; text-decoration: none;}
    .tcard .ttitle a:hover {color: #E62B1E;}
    .meta {color: #6b6b6b; font-size: .85rem; margin-bottom: .6rem;}
    .pill {display: inline-block; background: #f3f3f3; color: #555; padding: .15rem .75rem;
           border-radius: 999px; font-size: .75rem; margin: 0 .35rem .35rem 0; font-weight: 500;}
    .pill.hit {background: #E62B1E; color: #fff;}
    .why {font-size: .85rem; color: #b3170f; margin: .1rem 0 .5rem 0;}
    .desc {color: #444; font-size: .92rem; line-height: 1.55; margin: .3rem 0 .8rem 0;}
    .bar {background: #f1f1f1; border-radius: 999px; height: 9px; overflow: hidden;}
    .bar span {display: block; height: 100%; border-radius: 999px;
               background: linear-gradient(90deg, #ff8a5c, #E62B1E);
               transform-origin: left; animation: grow 1s ease both;}
    .score {font-weight: 700; color: #E62B1E; font-size: .85rem; margin-top: .35rem;}
    .watch {display: inline-block; margin-top: .7rem; background: #fdecea; color: #c4221a !important;
            padding: .35rem 1rem; border-radius: 999px; font-size: .82rem; font-weight: 600;
            text-decoration: none; transition: background .2s;}
    .watch:hover {background: #E62B1E; color: #fff !important;}

    .cmphead {background: #E62B1E; color: #fff; padding: .7rem 1rem; border-radius: 14px;
              font-weight: 700; font-family: 'Poppins', sans-serif; text-align: center;
              margin-bottom: .7rem; box-shadow: 0 6px 16px rgba(230,43,30,.25);}
    .mini {background: #fff; color: #222; border: 1px solid #eee; border-left: 5px solid #E62B1E;
           border-radius: 14px; padding: .8rem 1rem; margin-bottom: .7rem;
           box-shadow: 0 4px 12px rgba(0,0,0,.06); font-family: 'Poppins', sans-serif;}
    .mini .mt {font-weight: 600; font-size: .92rem; line-height: 1.35;}
    .mini .mt a {color: #1a1a1a; text-decoration: none;}
    .mini .mt a:hover {color: #E62B1E;}
    .mini .mm {color: #777; font-size: .78rem; margin: .2rem 0 .4rem 0;}
    .mini .ms {color: #E62B1E; font-weight: 700; font-size: .8rem;}

    .picked {background: linear-gradient(120deg, #1f1f1f, #3a3a3a); color: #fff;
             border-radius: 18px; padding: 1.3rem 1.5rem; margin: 1rem 0 1.4rem 0;
             animation: rise .5s ease both;}
    .picked .small {opacity: .7; font-size: .8rem; letter-spacing: .06em;}
    .picked .ptitle2 {color: #fff; margin: .3rem 0; font-size: 1.25rem; font-weight: 700;}
    .picked p {margin: .3rem 0 0 0; opacity: .85; font-size: .92rem; line-height: 1.55;}

    .tchart {background: #fff; border-radius: 18px; padding: 1.2rem 1.4rem;
             border: 1px solid #f1d8d3; box-shadow: 0 6px 18px rgba(0,0,0,.07);}
    .trow {display: flex; align-items: center; gap: .8rem; margin: .5rem 0; color: #222;
           font-family: 'Poppins', sans-serif;}
    .tname {flex: 0 0 120px; font-size: .88rem; font-weight: 500;}
    .mname {flex: 0 0 130px; font-size: .88rem; font-weight: 500;}
    .tbar {flex: 1; background: #f4f4f4; border-radius: 999px; height: 16px; overflow: hidden;}
    .tbar span {display: block; height: 100%; border-radius: 999px;
                background: linear-gradient(90deg, #ff8a5c, #E62B1E);
                transform-origin: left; animation: grow 1.1s ease both;}
    .tbar span.grey {background: linear-gradient(90deg, #dcdcdc, #a3a3a3);}
    .tcount {flex: 0 0 52px; text-align: right; font-size: .82rem; color: #666;}

    .rwrap {overflow-x: auto;}
    .rtable {width: 100%; border-collapse: collapse; background: #fff; border-radius: 16px;
             overflow: hidden; box-shadow: 0 6px 18px rgba(0,0,0,.07);
             font-family: 'Poppins', sans-serif; font-size: .9rem;}
    .rtable th {background: #E62B1E; color: #fff; padding: .75rem 1rem; text-align: left;
                font-weight: 600; white-space: nowrap;}
    .rtable td {padding: .7rem 1rem; border-bottom: 1px solid #f3e1dd; color: #222;}
    .rtable tr.best td {background: #fff1ee; font-weight: 700; color: #b3170f;}
    .rtable tr.base td {color: #888;}

    .flow {display: flex; flex-wrap: wrap; gap: .5rem; align-items: center; margin: .5rem 0 1.2rem 0;}
    .flow span {background: #fff; color: #222; border: 1px solid #eee; padding: .5rem 1rem;
                border-radius: 999px; font-size: .85rem; font-weight: 500;
                box-shadow: 0 3px 10px rgba(0,0,0,.06);}
    .flow .arrow {background: none; border: none; box-shadow: none; color: #E62B1E; padding: 0;}

    .footer {text-align: center; color: #888; font-size: .82rem; margin: 2.5rem 0 .5rem 0;
             padding-top: 1rem; border-top: 1px solid #f1d8d3;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ----------------------------------------------------------------------------
# Small helper functions
# ----------------------------------------------------------------------------
def esc(text):
    """Make text safe to place inside HTML (also fixes things like &amp; in the data)."""
    return escape(unescape(str(text))).replace("$", "&#36;")


def pretty(topic):
    """Nicer display name for a topic tag."""
    return TOPIC_NAMES.get(topic, topic.title())


def find_file(relative_path):
    """Look for a file next to app.py, then one folder above."""
    for folder in (BASE_DIR, BASE_DIR.parent):
        candidate = folder / relative_path
        if candidate.exists():
            return candidate
    return None


def parse_topics(raw):
    """Turn the topics text (like "['science', 'brain']") into a clean list."""
    raw = str(raw)
    found = re.findall(r"'([^']+)'", raw)
    if not found:
        found = [t for t in re.split(r"[,;|]", raw)]
    return [t.strip().lower() for t in found if 0 < len(t.strip()) <= 30]


def minmax(values):
    """Squeeze scores into a 0-1 range so different models can be mixed fairly."""
    values = np.asarray(values, dtype=float)
    span = values.max() - values.min()
    if span == 0:
        return np.zeros_like(values)
    return (values - values.min()) / span


def go_to(page):
    """Used by the buttons that jump to another page."""
    st.session_state["page"] = page


def pick_talk(talk_index):
    """Used by the quick-pick buttons on the Similar to a Talk page."""
    st.session_state["similar_pick"] = talk_index


def surprise(candidates):
    """Used by the Surprise me button."""
    st.session_state["similar_pick"] = random.choice(candidates)


def set_user(user_id):
    """Used by the sample-viewer buttons on the Personal Picks page."""
    st.session_state["user_text"] = user_id


# ----------------------------------------------------------------------------
# Loading data and preparing the models (runs once, then stays cached)
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Getting the recommender ready...")
def build_assets(talks_path, interactions_path):
    # ---- talks ----
    talks = pd.read_csv(talks_path)
    for col in ["title", "description", "topics", "event", "url"]:
        if col not in talks.columns:
            talks[col] = ""
        talks[col] = talks[col].fillna("").astype(str)

    if "speaker_1" in talks.columns:
        talks["speaker"] = talks["speaker_1"].fillna("Unknown").astype(str)
    elif "all_speakers" in talks.columns:
        talks["speaker"] = talks["all_speakers"].fillna("Unknown").astype(str)
    else:
        talks["speaker"] = "Unknown"

    if "views" not in talks.columns:
        talks["views"] = 0
    talks["views"] = pd.to_numeric(talks["views"], errors="coerce").fillna(0).astype(int)

    if "talk_id" not in talks.columns:
        talks["talk_id"] = np.arange(len(talks))
    talks = talks.drop_duplicates("talk_id").reset_index(drop=True)

    talks["topic_list"] = talks["topics"].apply(parse_topics)

    # Feature choice from Task 6 (Experiment 3): title + description + tags
    talks["features"] = (
        talks["title"] + " " + talks["description"] + " "
        + talks["topic_list"].apply(" ".join)
    )

    # ---- interactions (simulated) ----
    inter = pd.read_csv(interactions_path)
    lookup = {c.lower().strip(): c for c in inter.columns}

    def pick(*names):
        for name in names:
            if name in lookup:
                return lookup[name]
        return None

    user_col = pick("user_id", "userid", "user")
    talk_col = pick("talk_id", "item_id", "talkid")
    rating_col = pick("rating", "ratings", "score")
    if not (user_col and talk_col and rating_col):
        raise ValueError(
            "Could not find user / talk / rating columns in the interactions file. "
            f"Columns found: {list(inter.columns)}"
        )

    inter = inter[[user_col, talk_col, rating_col]].copy()
    inter.columns = ["user_id", "talk_id", "rating"]
    inter["user_id"] = inter["user_id"].astype(str).str.strip()
    inter["rating"] = pd.to_numeric(inter["rating"], errors="coerce")
    inter = inter.dropna()
    inter = inter[inter["talk_id"].isin(talks["talk_id"])]
    inter = inter.groupby(["user_id", "talk_id"], as_index=False)["rating"].mean()

    # user x talk matrix, missing = 0 (same zero-fill idea as Task 8)
    matrix_df = (
        inter.pivot(index="user_id", columns="talk_id", values="rating")
        .reindex(columns=talks["talk_id"])
        .fillna(0)
    )

    history = {
        user: dict(zip(group["talk_id"], group["rating"]))
        for user, group in inter.groupby("user_id")
    }

    # ---- content model (TF-IDF, computed once) ----
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2),
                                 min_df=2, max_features=20000)
    tfidf = vectorizer.fit_transform(talks["features"])

    # real subjects only (event / format tags like TEDx are left out)
    all_counts = Counter(t for tags in talks["topic_list"] for t in tags)
    topic_counts = Counter({t: c for t, c in all_counts.items() if t not in FORMAT_TAGS})
    top_topics = sorted(t for t, _ in topic_counts.most_common(60))

    return {
        "talks": talks,
        "interactions": inter,
        "history": history,
        "matrix": matrix_df.to_numpy(dtype=np.float32),
        "user_ids": matrix_df.index.tolist(),
        "id_to_idx": {tid: i for i, tid in enumerate(talks["talk_id"].tolist())},
        "vectorizer": vectorizer,
        "tfidf": tfidf,
        "top_topics": top_topics,
        "topic_counts": topic_counts,
    }


# ----------------------------------------------------------------------------
# Recommendation logic
# ----------------------------------------------------------------------------
def similar_talks(talk_idx, n):
    """Content-based: talks whose text looks most like the chosen talk."""
    sims = cosine_similarity(A["tfidf"][talk_idx], A["tfidf"]).ravel()
    sims[talk_idx] = -1  # never recommend the talk itself
    top = np.argsort(sims)[::-1][:n]
    best = sims[top].max()
    result = A["talks"].iloc[top].copy()
    # shown as "relative match": the closest talk = 100%, others compared to it
    result["score"] = sims[top] / best if best > 0 else sims[top]
    return result


def content_scores(ratings, interests):
    """Score every talk by how close it is to the viewer's taste profile."""
    profile_parts = []

    liked_ids = [t for t, r in ratings.items() if r >= LIKE_THRESHOLD and t in A["id_to_idx"]]
    if not liked_ids and ratings:  # nobody rated 4+, so use their best-rated talks
        best = sorted(ratings, key=ratings.get, reverse=True)[:3]
        liked_ids = [t for t in best if t in A["id_to_idx"]]
    if liked_ids:
        rows = [A["id_to_idx"][t] for t in liked_ids]
        profile_parts.append(np.asarray(A["tfidf"][rows].mean(axis=0)))

    if interests:
        profile_parts.append(A["vectorizer"].transform([" ".join(interests)]).toarray())

    if not profile_parts:
        return None
    profile = np.mean(profile_parts, axis=0)
    return minmax(cosine_similarity(profile, A["tfidf"]).ravel())


def collaborative_scores(ratings, own_row=None):
    """Score talks using what the most similar viewers rated highly."""
    vector = np.zeros(A["matrix"].shape[1], dtype=np.float32)
    for talk_id, rating in ratings.items():
        if talk_id in A["id_to_idx"]:
            vector[A["id_to_idx"][talk_id]] = rating
    if not vector.any():
        return None

    sims = cosine_similarity(vector.reshape(1, -1), A["matrix"])[0]
    if own_row is not None:
        sims[own_row] = 0  # a user should not be their own neighbour
    top = np.argsort(sims)[::-1][:NEIGHBOURS]
    top = top[sims[top] > 0]
    if len(top) == 0:
        return None

    scores = sims[top] @ A["matrix"][top] / sims[top].sum()
    return minmax(scores)


def personal_recommendations(ratings, interests, mode, weight, n, own_row=None):
    """Returns (results_dataframe_or_None, message)."""
    cb = content_scores(ratings, interests)
    cf = collaborative_scores(ratings, own_row)
    message = ""

    if mode == "content":
        final = cb
        if final is None:
            return None, "Content-based picks need at least one interest or one rating."
    elif mode == "collab":
        final = cf
        if final is None:
            return None, ("Collaborative picks need at least one rating, because they "
                          "work by finding viewers with a similar rating history.")
    else:  # hybrid
        if cb is not None and cf is not None:
            final = weight * cf + (1 - weight) * cb
        elif cb is not None:
            final = cb
            message = ("Heads up: with only interests (no ratings) there is nothing for "
                       "collaborative filtering to compare, so these picks come from "
                       "the content side alone. Add a few ratings to unlock the full hybrid.")
        elif cf is not None:
            final = cf
            message = "No interests given, so these picks lean on similar viewers only."
        else:
            return None, "Please pick at least one interest or rate at least one talk."

    final = final.copy()
    for talk_id in ratings:  # hide talks the viewer has already rated
        if talk_id in A["id_to_idx"]:
            final[A["id_to_idx"][talk_id]] = -np.inf
    top = np.argsort(final)[::-1][:n]
    top = [i for i in top if np.isfinite(final[i])]

    result = A["talks"].iloc[top].copy()
    result["score"] = final[top]
    return result, message


def taste_topics(ratings, interests):
    """All the topics we know the viewer likes (their interests + topics of liked talks)."""
    topics = set(interests)
    for talk_id, rating in ratings.items():
        if rating >= LIKE_THRESHOLD and talk_id in A["id_to_idx"]:
            topics.update(A["talks"].at[A["id_to_idx"][talk_id], "topic_list"])
    return topics - FORMAT_TAGS


# ----------------------------------------------------------------------------
# Display helpers (HTML cards)
# ----------------------------------------------------------------------------
def talk_card(row, rank, label="Match", highlight=None, because="your taste"):
    highlight = highlight or set()
    title = esc(row["title"])
    url = row["url"]
    title_html = f'<a href="{esc(url)}" target="_blank">{title}</a>' if url else title

    description = " ".join(unescape(str(row["description"])).split())
    if len(description) > 230:
        description = description[:227].rsplit(" ", 1)[0] + "..."
    if not description:
        description = "No description available."

    topics = sorted(row["topic_list"], key=lambda t: t not in highlight)[:5]
    pills = "".join(
        f'<span class="pill{" hit" if t in highlight else ""}">{esc(t)}</span>' for t in topics
    )
    shared = [t for t in row["topic_list"] if t in highlight][:3]
    why = ""
    if shared:
        names = ", ".join(pretty(t) for t in shared)
        why = f'<div class="why">✨ Shares <b>{esc(names)}</b> with {esc(because)}</div>'

    watch = f'<a class="watch" href="{esc(url)}" target="_blank">▶ Watch on TED</a>' if url else ""
    percent = int(round(max(min(float(row["score"]), 1.0), 0.0) * 100))

    return (
        f'<div class="tcard" style="animation-delay:{rank * 0.07:.2f}s">'
        f'<div class="rank">#{rank}</div>'
        f'<div class="body">'
        f'<div class="ttitle">{title_html}</div>'
        f'<div class="meta">🎤 {esc(row["speaker"])} &nbsp;·&nbsp; 📍 {esc(row["event"] or "TED")}'
        f' &nbsp;·&nbsp; 👁 {int(row["views"]):,} views</div>'
        f'<div>{pills}</div>'
        f'{why}'
        f'<div class="desc">{esc(description)}</div>'
        f'<div class="bar"><span style="width:{percent}%"></span></div>'
        f'<div class="score">{label}: {percent}%</div>'
        f'{watch}'
        f'</div></div>'
    )


def show_cards(results, label="Match", highlight=None, because="your taste"):
    for rank, (_, row) in enumerate(results.iterrows(), start=1):
        st.markdown(talk_card(row, rank, label, highlight, because), unsafe_allow_html=True)


def mini_card(row, rank, highlight):
    title = esc(row["title"])
    url = row["url"]
    title_html = f'<a href="{esc(url)}" target="_blank">{title}</a>' if url else title
    percent = int(round(max(min(float(row["score"]), 1.0), 0.0) * 100))
    shared = [t for t in row["topic_list"] if t in highlight][:2]
    pills = "".join(f'<span class="pill hit">{esc(t)}</span>' for t in shared)
    return (
        f'<div class="mini"><div class="mt">#{rank} · {title_html}</div>'
        f'<div class="mm">🎤 {esc(row["speaker"])}</div>{pills}'
        f'<div class="ms">Match: {percent}%</div></div>'
    )


def stat_card(icon, number, label):
    return (f'<div class="stat"><div class="ico">{icon}</div>'
            f'<div class="num">{esc(number)}</div><div class="lbl">{esc(label)}</div></div>')


def feature_card(icon, title, text):
    return (f'<div class="feat"><div class="ico">{icon}</div>'
            f'<div class="ftitle">{esc(title)}</div><p>{esc(text)}</p></div>')


def page_header(title, subtitle):
    st.markdown(f'<div class="pagehead"><div class="ptitle">{esc(title)}</div>'
                f'<p>{esc(subtitle)}</p></div>', unsafe_allow_html=True)


def topic_bars(pairs):
    biggest = pairs[0][1]
    rows = "".join(
        f'<div class="trow"><div class="tname">{esc(pretty(name))}</div>'
        f'<div class="tbar"><span style="width:{count / biggest * 100:.0f}%"></span></div>'
        f'<div class="tcount">{count:,}</div></div>'
        for name, count in pairs
    )
    return f'<div class="tchart">{rows}</div>'


def metric_bars(rows, key):
    biggest = max(r[key] for r in rows)
    out = ""
    for r in rows:
        css = "grey" if r.get("base") else ""
        out += (f'<div class="trow"><div class="mname">{esc(r["short"])}</div>'
                f'<div class="tbar"><span class="{css}" style="width:{r[key] / biggest * 100:.0f}%"></span></div>'
                f'<div class="tcount">{r[key]:.3f}</div></div>')
    return f'<div class="tchart">{out}</div>'


def results_table(rows, k):
    head = (f"<tr><th>Model</th><th>Precision@{k}</th><th>Recall@{k}</th>"
            f"<th>Hit rate@{k}</th></tr>")
    body = ""
    for r in rows:
        css = "best" if r.get("best") else ("base" if r.get("base") else "")
        body += (f'<tr class="{css}"><td>{esc(r["model"])}</td><td>{r["p"]:.3f}</td>'
                 f'<td>{r["r"]:.3f}</td><td>{r["h"]:.3f}</td></tr>')
    return f'<div class="rwrap"><table class="rtable">{head}{body}</table></div>'


def steps_strip():
    steps = [
        ("1", "Pick", "Search for a talk you loved, or choose the topics you enjoy."),
        ("2", "Match", "Our models find talks with similar topics and similar viewers."),
        ("3", "Watch", "Open any recommendation on TED and enjoy it."),
    ]
    items = "".join(
        f'<div class="step"><div class="snum">{num}</div>'
        f'<div class="stitle">{title}</div><p>{text}</p></div>'
        for num, title, text in steps
    )
    return f'<div class="steps">{items}</div>'


def fact_cards():
    talks = A["talks"]
    top = talks.sort_values("views", ascending=False).iloc[0]
    total = talks["views"].sum()
    speakers = talks.loc[talks["speaker"].str.lower() != "unknown", "speaker"].value_counts()

    cards = [
        ("👁 TOTAL VIEWS", f"{total / 1e9:.1f} billion", "across every talk in our collection"),
        ("🏆 MOST-WATCHED TALK", top["title"], f"{int(top['views']):,} views"),
    ]
    if not speakers.empty:
        cards.append(("🎙 MOST TALKS BY ONE SPEAKER", speakers.index[0],
                      f"{int(speakers.iloc[0])} talks"))
    return "".join(
        f'<div class="fact"><div class="fk">{esc(k)}</div>'
        f'<div class="fv">{esc(v)}</div><div class="fs">{esc(s)}</div></div>'
        for k, v, s in cards
    )


def footer():
    st.markdown(
        f'<div class="footer">Built with Python · scikit-learn · Streamlit &nbsp;|&nbsp; '
        f'{esc(AUTHOR)} · {esc(PROJECT_LINE)}</div>',
        unsafe_allow_html=True,
    )


def compare_view(ratings, interests, weight, n, own_row):
    """Show the three models side by side."""
    n = min(n, 5)
    highlight = taste_topics(ratings, interests)
    setups = [("📚 Content-based", "content"), ("👥 Collaborative", "collab"),
              ("🤝 Hybrid", "hybrid")]

    for col, (title, mode) in zip(st.columns(3), setups):
        with col:
            st.markdown(f'<div class="cmphead">{title}</div>', unsafe_allow_html=True)
            results, message = personal_recommendations(ratings, interests, mode, weight, n, own_row)
            if results is None or results.empty:
                st.warning(message or "No new talks to suggest here.")
                continue
            if message:
                st.caption(message)
            for rank, (_, row) in enumerate(results.iterrows(), start=1):
                st.markdown(mini_card(row, rank, highlight), unsafe_allow_html=True)


# ----------------------------------------------------------------------------
# Pages
# ----------------------------------------------------------------------------
def page_home():
    st.markdown(
        """
        <div class="hero">
          <div class="badge">CONTENT-BASED &nbsp;·&nbsp; COLLABORATIVE &nbsp;·&nbsp; HYBRID</div>
          <div class="htitle">🎤 TED Talks Recommendation System</div>
          <p>Too many talks, too little time. Tell us what you like and we'll
          point you to the talks worth your next 18 minutes.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    topic_counts = A["topic_counts"]
    stats = [
        ("🎬", f"{len(A['talks']):,}", "TED talks"),
        ("🏷️", f"{len(topic_counts):,}", "Topics covered"),
        ("👥", f"{len(A['user_ids']):,}", "Simulated viewers"),
        ("⭐", f"{len(A['interactions']):,}", "Simulated ratings"),
    ]
    for col, (icon, number, label) in zip(st.columns(4), stats):
        col.markdown(stat_card(icon, number, label), unsafe_allow_html=True)

    best = next(r for r in RESULTS[5] if r.get("best"))
    rand = next(r for r in RESULTS[5] if r["short"] == "Random")
    st.write("")
    st.subheader("How well does it work?")
    perf = [
        ("🏆", f"{best['p']:.3f}", "Hybrid Precision@5"),
        ("🎯", f"{best['h'] * 100:.1f}%", "Viewers with a good pick in their top 5"),
        ("📈", f"{best['p'] / rand['p']:.1f}×", "More precise than random picks"),
    ]
    for col, (icon, number, label) in zip(st.columns(3), perf):
        col.markdown(stat_card(icon, number, label), unsafe_allow_html=True)
    st.caption("From our Task 10 evaluation of the final Hybrid model "
               "(40% collaborative + 60% content), tested on held-out ratings.")

    st.write("")
    st.subheader("How it works in 3 steps")
    st.markdown(steps_strip(), unsafe_allow_html=True)

    st.subheader("Where would you like to start?")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(feature_card("🔎", "Similar to a talk",
                                 "Loved a talk? Pick it and we'll find others with a "
                                 "similar message, topic and feel."), unsafe_allow_html=True)
        st.button("Open Similar to a Talk →", key="go_similar", on_click=go_to, args=(PAGE_SIMILAR,))
    with c2:
        st.markdown(feature_card("🎯", "Personal picks",
                                 "Choose your interests or rate a few talks and get a list "
                                 "made just for you."), unsafe_allow_html=True)
        st.button("Open Personal Picks →", key="go_picks", on_click=go_to, args=(PAGE_PICKS,))
    with c3:
        st.markdown(feature_card("ℹ️", "How it works",
                                 "A plain-English look at the three models and how well "
                                 "they scored."), unsafe_allow_html=True)
        st.button("Open How It Works →", key="go_about", on_click=go_to, args=(PAGE_ABOUT,))

    st.write("")
    st.subheader("TED at a glance")
    left, right = st.columns([3, 2])
    with left:
        st.markdown(topic_bars(topic_counts.most_common(10)), unsafe_allow_html=True)
    with right:
        st.markdown(fact_cards(), unsafe_allow_html=True)

    st.write("")
    st.subheader("Most-watched talks of all time")
    popular = A["talks"].sort_values("views", ascending=False).head(3).copy()
    popular["score"] = popular["views"] / popular["views"].max()
    show_cards(popular, label="Popularity")
    footer()


def page_similar():
    page_header("🔎 Find talks similar to one you like",
                "Pick a talk and see what sits closest to it. No typing needed unless you want to.")

    talks = A["talks"]
    ordered = talks.sort_values("views", ascending=False).index.tolist()

    st.markdown("**1. Choose a talk you like**")
    st.selectbox(
        "Open the list, or type part of a title or speaker's name",
        ordered, index=None, key="similar_pick",
        format_func=lambda i: f"{talks.at[i, 'title']}  —  {talks.at[i, 'speaker']}",
        placeholder="Start typing a title or speaker name...",
    )

    st.caption("Not sure? Click one of the most-watched talks:")
    columns = st.columns(4)
    for col, idx in zip(columns * 2, ordered[:8]):
        full = talks.at[idx, "title"]
        label = full if len(full) <= 30 else full[:28].rstrip() + "…"
        with col:
            st.button(label, key=f"qp_{idx}", on_click=pick_talk, args=(idx,), help=full)

    st.button("🎲 Surprise me with a popular talk", key="surprise",
              on_click=surprise, args=(ordered[:300],))

    n = st.slider("How many recommendations?", 3, 15, 5)

    chosen = st.session_state.get("similar_pick")
    if chosen is None or chosen not in talks.index:
        st.info("Pick a talk above and your matches will appear here.")
        footer()
        return

    description = " ".join(unescape(str(talks.at[chosen, "description"])).split())
    st.markdown(
        f'<div class="picked"><div class="small">YOU PICKED</div>'
        f'<div class="ptitle2">{esc(talks.at[chosen, "title"])}</div>'
        f'<div class="small">🎤 {esc(talks.at[chosen, "speaker"])}</div>'
        f'<p>{esc(description[:300])}</p></div>',
        unsafe_allow_html=True,
    )

    st.subheader("You might also enjoy")
    with st.spinner("Finding similar talks..."):
        results = similar_talks(chosen, n)
    show_cards(results, label="Match",
               highlight=set(talks.at[chosen, "topic_list"]) - FORMAT_TAGS,
               because="this talk")
    footer()


def returning_viewer(mode, weight, n):
    example = ", ".join(A["user_ids"][:3])
    user_text = st.text_input("Your user ID", key="user_text",
                              placeholder=f"e.g. {A['user_ids'][0]}").strip()

    st.caption("No ID handy? Click a sample viewer:")
    for col, uid in zip(st.columns(4), A["user_ids"][:4]):
        with col:
            st.button(f"Use {uid}", key=f"su_{uid}", on_click=set_user, args=(uid,))

    if st.button("Get my recommendations", type="primary"):
        st.session_state["show_picks"] = "returning"
    if st.session_state.get("show_picks") != "returning":
        return

    if not user_text:
        st.warning("Please enter your user ID first.")
        return
    id_lookup = {u.lower(): u for u in A["user_ids"]}
    if user_text.lower() not in id_lookup:
        st.error(f"We couldn't find a viewer with ID “{user_text}”. "
                 f"Please check it and try again (for example: {example}).")
        return

    user_id = id_lookup[user_text.lower()]
    ratings = A["history"].get(user_id, {})
    own_row = A["user_ids"].index(user_id)

    if not ratings:
        st.warning("This viewer has no ratings yet, so we can't personalise.")
        return

    with st.expander(f"Talks {user_id} rated highest"):
        titles = A["talks"].set_index("talk_id")["title"]
        for talk_id in sorted(ratings, key=ratings.get, reverse=True)[:5]:
            st.write(f"⭐ {ratings[talk_id]:.0f}  ·  {titles.get(talk_id, talk_id)}")

    run_and_show(ratings, [], mode, weight, n, own_row)


def new_viewer(mode, weight, n):
    st.markdown("#### Step 1: Choose your interests")
    interests = st.multiselect("Topics you enjoy", A["top_topics"], format_func=pretty,
                               placeholder="Pick as many as you like")

    st.markdown("#### Step 2: Rate a few talks (optional, but it makes picks sharper)")
    talks = A["talks"]
    pick_col, rate_col, add_col = st.columns([4, 2, 1])
    with pick_col:
        talk_pick = st.selectbox("Search a talk by typing its title",
                                 list(talks.index), index=None,
                                 format_func=lambda i: talks.at[i, "title"],
                                 placeholder="Start typing...")
    with rate_col:
        stars = st.slider("Your rating", 1, 5, 5)
    with add_col:
        st.write("")
        st.write("")
        add_clicked = st.button("Add")

    if add_clicked:
        if talk_pick is None:
            st.warning("Please pick a talk before adding a rating.")
        else:
            st.session_state["my_ratings"][int(talks.at[talk_pick, "talk_id"])] = stars

    my_ratings = st.session_state["my_ratings"]
    if my_ratings:
        titles = talks.set_index("talk_id")["title"]
        pills = "".join(
            f'<span class="pill hit">⭐ {given} · {esc(titles.get(talk_id, talk_id))}</span>'
            for talk_id, given in my_ratings.items()
        )
        st.markdown(f"**Your ratings so far:**<br>{pills}", unsafe_allow_html=True)
        if st.button("Clear my ratings"):
            st.session_state["my_ratings"] = {}
            st.rerun()

    st.markdown("#### Step 3: Get your picks")
    if st.button("Recommend for me", type="primary"):
        st.session_state["show_picks"] = "new"
    if st.session_state.get("show_picks") != "new":
        return

    if not interests and not my_ratings:
        st.warning("Please choose at least one interest or rate at least one talk "
                   "so we know what you like.")
        return
    run_and_show(dict(my_ratings), interests, mode, weight, n, None)


def page_personal():
    page_header("🎯 Personal picks", "Tell us your taste, and we'll do the searching.")
    st.session_state.setdefault("my_ratings", {})

    mode_label = st.radio(
        "How should we choose for you?",
        ["Hybrid (best of both)",
         "Content-based (talks like the ones I like)",
         "Collaborative (what similar viewers enjoyed)",
         "Compare all three side by side"],
        horizontal=True,
    )
    if mode_label.startswith("Content"):
        mode = "content"
    elif mode_label.startswith("Collaborative"):
        mode = "collab"
    elif mode_label.startswith("Compare"):
        mode = "compare"
    else:
        mode = "hybrid"
    st.caption(MODE_HELP[mode])

    who = st.radio("Who is asking?",
                   ["I'm a returning viewer (I have a user ID)", "I'm new here"],
                   horizontal=True)
    n = st.slider("How many recommendations?", 3, 15, 5)
    if mode == "compare" and n > 5:
        st.caption("Showing the top 5 per model so the three columns stay easy to read.")

    with st.expander("Advanced settings"):
        weight = st.slider("Hybrid weight on collaborative side", 0.0, 1.0,
                           DEFAULT_HYBRID_WEIGHT, 0.05,
                           help="0 = only content, 1 = only similar viewers. "
                                "0.4 was the best weight in our Task 10 experiment.")

    if who.startswith("I'm a returning"):
        returning_viewer(mode, weight, n)
    else:
        new_viewer(mode, weight, n)


def run_and_show(ratings, interests, mode, weight, n, own_row):
    if mode == "compare":
        st.success("Here is how the three models see your taste, side by side")
        with st.spinner("Asking all three models..."):
            compare_view(ratings, interests, weight, n, own_row)
        footer()
        return

    with st.spinner("Finding talks you'll love..."):
        results, message = personal_recommendations(ratings, interests, mode, weight, n, own_row)
    if results is None:
        st.warning(message)
        return
    if message:
        st.info(message)
    if results.empty:
        st.warning("We couldn't find new talks to suggest. Try adding more interests or ratings.")
        return
    name = {"hybrid": "Hybrid", "content": "Content-based", "collab": "Collaborative"}[mode]
    st.success(f"Here are your top {len(results)} picks ({name} model)")
    show_cards(results, label="Match", highlight=taste_topics(ratings, interests),
               because="your taste")
    footer()


def page_about():
    page_header("ℹ️ How it works", "Three recommenders, explained the way you'd explain them to a friend.")

    st.markdown(
        '<div class="flow"><span>📥 TED data</span><span class="arrow">➜</span>'
        '<span>🧹 Cleaning</span><span class="arrow">➜</span>'
        '<span>🔤 TF-IDF text features</span><span class="arrow">➜</span>'
        '<span>🤝 Three models</span><span class="arrow">➜</span>'
        '<span>🖥️ This app</span></div>',
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(feature_card("📚", "Content-based: the bookshelf neighbour",
                                 "Each talk's title, description and tags become numbers "
                                 "(TF-IDF). Talks whose numbers sit close together are "
                                 "neighbours on the shelf. Like one, and we hand you its "
                                 "neighbours."), unsafe_allow_html=True)
    with c2:
        st.markdown(feature_card("👥", "Collaborative: the friend with your taste",
                                 "We find viewers whose ratings look like yours and borrow "
                                 "what they loved that you haven't seen yet. No text needed, "
                                 "just rating patterns."), unsafe_allow_html=True)
    with c3:
        st.markdown(feature_card("🤝", "Hybrid: ask both, then blend",
                                 "Both scores are put on the same 0 to 1 scale and mixed: "
                                 "40% from similar viewers and 60% from talk content. "
                                 "Talks you already rated are hidden."),
                    unsafe_allow_html=True)

    st.write("")
    st.subheader("How well do the models perform?")
    st.markdown(
        "- **Precision@K:** of the K talks we recommend, how many did the viewer actually like?\n"
        "- **Recall@K:** of all the talks the viewer would like, how many did we find?\n"
        "- **Hit rate@K:** how many viewers got at least one good talk in their top K?\n"
        "- **Random** and **Popularity** are simple baselines. A real model has to beat them."
    )
    tab5, tab3 = st.tabs(["Top 5 picks (final)", "Top 3 picks"])
    for tab, k in ((tab5, 5), (tab3, 3)):
        with tab:
            st.markdown(results_table(RESULTS[k], k), unsafe_allow_html=True)
            st.write("")
            st.markdown(f"**Precision@{k} at a glance** (higher is better, grey bars are baselines)")
            st.markdown(metric_bars(RESULTS[k], "p"), unsafe_allow_html=True)
    st.caption("Scores come from our Task 10 evaluation on held-out ratings, confirmed on fresh splits. "
               "The ratings are simulated, so read this as proof that the method works, "
               "not a promise about real viewers.")

    st.subheader("Why a 40 / 60 blend?")
    st.write("We tried every collaborative weight from 0 (content only) to 1 (collaborative only) "
             "in steps of 0.1. Both Precision and Recall peaked at 0.4, so the hybrid uses "
             "40% collaborative and 60% content.")
    st.line_chart(WEIGHT_SWEEP, x="Collaborative weight", y=["Precision@5", "Recall@5"],
                  color=["#E62B1E", "#555555"])

    st.subheader("What about brand-new viewers?")
    st.write("When we tested viewers with no history at all, none of the models beat random picks. "
             "So instead of guessing, the app asks new viewers to choose their interests or rate "
             "a few talks first. That is why the “I'm new here” path has those steps.")

    st.subheader("How to read the Match %")
    st.write("The percentage compares the recommended talks with each other. "
             "100% is the best fit found for you right now, and the rest are measured against it. "
             "Red topic pills show what a recommendation shares with your taste.")

    st.subheader("Honest limitations")
    st.markdown(
        "- **Simulated ratings:** the viewer ratings were generated for this project, "
        "not collected from real people.\n"
        "- **Cold start:** with zero history no model beat random, so new viewers go through "
        "a quick onboarding (interests or a few ratings).\n"
        "- **Sparse data:** most viewers rate only a handful of the 4,000+ talks, "
        "which limits collaborative filtering.\n"
        "- **Text-only understanding:** the content model reads words, not tone or delivery."
    )
    footer()


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
talks_path = find_file(TALKS_FILE)
interactions_path = find_file(INTERACTIONS_FILE)

if talks_path is None or interactions_path is None:
    st.error("Some data files are missing. Please make sure these exist next to app.py:")
    st.code(f"{TALKS_FILE}\n{INTERACTIONS_FILE}")
    st.stop()

try:
    A = build_assets(str(talks_path), str(interactions_path))
except Exception as error:
    st.error("The app could not load its data.")
    st.code(str(error))
    st.stop()

st.sidebar.markdown('<div class="brand">🎤 TED <span>Recommender</span></div>',
                    unsafe_allow_html=True)
st.session_state.setdefault("page", PAGE_HOME)
page = st.sidebar.radio("Go to", PAGES, key="page")
st.sidebar.caption("Interaction data in this project is simulated.")

if page == PAGE_HOME:
    page_home()
elif page == PAGE_SIMILAR:
    page_similar()
elif page == PAGE_PICKS:
    page_personal()
else:
    page_about()