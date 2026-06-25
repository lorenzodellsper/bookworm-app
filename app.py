"""
Bookworm — a Goodreads recommendation app
OPAN 6604 Project 2

Pipeline: KNNWithMeans collaborative filtering generates candidate books for a user,
then Google's Gemini re-ranks them against the user's stated mood, genre, and era.

Run with:  streamlit run app.py
The Gemini API key is entered on the Profile page at runtime and never stored in code.
"""

import streamlit as st
import pandas as pd
import numpy as np
import json
import os
from collections import defaultdict
from datetime import date as _date
from pydantic import BaseModel, Field

# ----------------------------------------------------------------------------
# Pure-Python KNNWithMeans — drop-in replacement for scikit-surprise.
# Uses user-based cosine similarity on mean-centered ratings.
# ----------------------------------------------------------------------------
class _Pred:
    def __init__(self, est): self.est = est

class KNNWithMeans:
    def __init__(self, k=40, verbose=False, **kwargs):
        self.k = k
        self._sim_cache = {}

    def fit(self, ratings: pd.DataFrame):
        """ratings: DataFrame with columns user_id, book_id, rating."""
        self.user_mean = ratings.groupby("user_id")["rating"].mean().to_dict()

        # user -> {book_id: centered_rating}
        self._user_centered = {}
        self._user_norm = {}
        for uid, grp in ratings.groupby("user_id"):
            mu = self.user_mean[uid]
            centered = dict(zip(grp["book_id"], grp["rating"] - mu))
            self._user_centered[uid] = centered
            norm = float(np.sqrt(sum(v * v for v in centered.values())))
            self._user_norm[uid] = norm

        # book -> {user_id: raw_rating}
        self._item_raters = {}
        for bid, grp in ratings.groupby("book_id"):
            self._item_raters[bid] = dict(zip(grp["user_id"], grp["rating"]))

        self._sim_cache = {}
        return self

    def _sim(self, u, v):
        key = (u, v) if u < v else (v, u)
        if key in self._sim_cache:
            return self._sim_cache[key]
        uc = self._user_centered.get(u, {})
        vc = self._user_centered.get(v, {})
        common = set(uc) & set(vc)
        if not common:
            self._sim_cache[key] = 0.0
            return 0.0
        dot = sum(uc[i] * vc[i] for i in common)
        nu, nv = self._user_norm.get(u, 0), self._user_norm.get(v, 0)
        s = (dot / (nu * nv)) if nu and nv else 0.0
        self._sim_cache[key] = s
        return s

    def predict(self, user_id, item_id):
        mu = self.user_mean.get(user_id, 3.0)
        raters = self._item_raters.get(item_id, {})
        if not raters:
            return _Pred(mu)
        sims = [(v, self._sim(user_id, v)) for v in raters if v != user_id]
        sims = sorted(((v, s) for v, s in sims if s > 0), key=lambda x: -x[1])[:self.k]
        if not sims:
            return _Pred(mu)
        num = sum(s * (raters[v] - self.user_mean.get(v, 3.0)) for v, s in sims)
        denom = sum(abs(s) for _, s in sims)
        est = mu + (num / denom if denom else 0)
        return _Pred(max(1.0, min(5.0, est)))

# ----------------------------------------------------------------------------
# State persistence — saves everything to bookworm_state.json next to app.py
# ----------------------------------------------------------------------------
_STATE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bookworm_state.json")

def _restore_key(k):
    """JSON forces dict keys to strings; convert back to int where possible."""
    try:
        return int(k)
    except (ValueError, TypeError):
        return k

def _load_persisted():
    if not os.path.exists(_STATE_FILE):
        return {}
    try:
        with open(_STATE_FILE) as f:
            return json.load(f)
    except Exception:
        return {}

def _save_state():
    tracker_out = {}
    for k, v in st.session_state.tracker.items():
        entry = dict(v)
        if isinstance(entry.get("start_date"), _date):
            entry["start_date"] = entry["start_date"].isoformat()
        tracker_out[str(k)] = entry
    data = {
        "theme": st.session_state.theme,
        "reading_list": {str(k): v for k, v in st.session_state.reading_list.items()},
        "tracker": tracker_out,
        "last_picks": st.session_state.get("last_picks", []),
        "last_candidates": st.session_state.get("last_candidates", []),
        "last_prefs": st.session_state.get("last_prefs", {}),
        "recommendation_history": st.session_state.get("recommendation_history", []),
    }
    try:
        with open(_STATE_FILE, "w") as f:
            json.dump(data, f, indent=2)
    except Exception:
        pass

# ----------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------
USER_ID = 314           # hardcoded demo reader
N_CANDIDATES = 15       # CF candidate pool size
TOP_K = 5               # final re-ranked list length
MIN_RATINGS = 20        # popularity filter for candidates
GEMINI_MODEL = "gemini-2.5-flash-lite"

MOOD_OPTIONS = ["No preference", "Uplifting", "Dark and atmospheric",
                "Fast-paced and thrilling", "Thought-provoking",
                "Cozy and comforting", "Emotional"]
GENRE_OPTIONS = ["No preference", "Fantasy", "Mystery/Thriller", "Literary fiction",
                 "Romance", "Sci-fi", "Non-fiction/History", "Graphic novel/Comics"]
ERA_OPTIONS = ["No preference", "Contemporary (2000+)",
               "Modern classics (1900-1999)", "Classics (pre-1900)"]

# ----------------------------------------------------------------------------
# Color themes — all academic, all distinct
# ----------------------------------------------------------------------------
THEMES = {
    "Berry & Cream": {
        "bg": "#FBF8F2", "card": "#FFFFFF", "primary": "#6D2E46",
        "primary_hover": "#88394F", "accent": "#A26769", "text": "#2B2B2B",
        "muted": "#8A7A72", "sidebar": "#F3EAEE",
    },
    "Forest & Parchment": {
        "bg": "#F6F4EC", "card": "#FFFFFF", "primary": "#2F5241",
        "primary_hover": "#3D6B54", "accent": "#7A9B76", "text": "#26302A",
        "muted": "#7C8478", "sidebar": "#E9EFE6",
    },
    "Ink & Sky": {
        "bg": "#F4F6FA", "card": "#FFFFFF", "primary": "#1F3A5F",
        "primary_hover": "#2C4F7C", "accent": "#5B7DA8", "text": "#1E2A38",
        "muted": "#7A8694", "sidebar": "#E6EDF6",
    },
}

st.set_page_config(page_title="Bookworm", page_icon="📖", layout="centered")

# session defaults — load from file on first run, then rely on session_state
if "state_loaded" not in st.session_state:
    _p = _load_persisted()

    st.session_state.theme = _p.get("theme", "Berry & Cream")

    st.session_state.reading_list = {
        _restore_key(k): v for k, v in _p.get("reading_list", {}).items()
    }

    tracker = {}
    for k, v in _p.get("tracker", {}).items():
        entry = dict(v)
        if entry.get("start_date"):
            try:
                entry["start_date"] = _date.fromisoformat(entry["start_date"])
            except Exception:
                entry["start_date"] = None
        tracker[_restore_key(k)] = entry
    st.session_state.tracker = tracker

    st.session_state.last_picks = _p.get("last_picks", [])
    st.session_state.last_candidates = _p.get("last_candidates", [])
    st.session_state.last_prefs = _p.get("last_prefs", {})
    st.session_state.recommendation_history = _p.get("recommendation_history", [])

    # API key: secrets take priority, then empty (manual entry)
    st.session_state.api_key = st.secrets.get("GEMINI_API_KEY", "")
    st.session_state.api_key_from_secrets = bool(st.secrets.get("GEMINI_API_KEY", ""))

    st.session_state.page = "Discover"
    st.session_state.state_loaded = True

T = THEMES[st.session_state.theme]

# ----------------------------------------------------------------------------
# Styling — driven by the active theme
# ----------------------------------------------------------------------------
st.markdown(f"""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,400;9..144,500;9..144,600&family=Bitter:wght@400;500;600&display=swap');

  .stApp {{ background-color: {T['bg']}; }}

  html, body, [class*="css"] {{ font-family: 'Bitter', Georgia, serif; }}

  h1, h2, h3 {{
    font-family: 'Fraunces', Georgia, serif !important;
    color: {T['primary']} !important;
    letter-spacing: -0.3px;
  }}
  h1 {{ font-size: 2.5rem !important; }}
  h2 {{ font-size: 1.7rem !important; }}
  h3 {{ font-size: 1.3rem !important; }}

  .stApp, .stMarkdown, p, label, span {{ font-size: 1.1rem; font-family: 'Bitter', serif; }}

  /* captions / help text — bump up from tiny default */
  .stCaption, [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {{
    font-size: 1rem !important; color: {T['muted']} !important;
  }}

  section[data-testid="stSidebar"] {{ background-color: {T['sidebar']}; }}
  section[data-testid="stSidebar"] * {{ color: {T['primary']}; }}

  .book-card {{
    background: {T['card']}; border-radius: 16px; padding: 20px 24px;
    margin-bottom: 16px; box-shadow: 0 3px 10px rgba(0,0,0,0.07);
    border: 1px solid rgba(0,0,0,0.04);
  }}
  .book-title {{ font-family: 'Fraunces', serif; font-size: 1.3rem; font-weight: 600;
                 color: {T['primary']}; margin-bottom: 3px; }}
  .book-meta {{ font-size: 1rem; color: {T['muted']}; margin-bottom: 10px; }}
  .book-reason {{ font-size: 1.1rem; color: {T['text']}; font-style: italic; line-height: 1.5; }}

  .stButton button {{
    background-color: transparent; color: {T['primary']};
    border: 2px solid {T['primary']}; border-radius: 24px;
    font-weight: 600; padding: 6px 20px; transition: all 0.15s ease;
  }}
  .stButton button:hover {{
    background-color: {T['primary']}; color: {T['card']};
    border-color: {T['primary']};
  }}
  .stButton button:hover * {{ color: {T['card']}; }}

  /* active / primary buttons — force white label so it never washes out */
  .stButton button[kind="primary"] {{
    background-color: {T['primary']}; color: {T['card']}; border: 2px solid {T['primary']};
  }}
  .stButton button[kind="primary"] * {{ color: {T['card']} !important; }}
  .stButton button[kind="primary"]:hover {{ background-color: {T['primary_hover']}; }}

  div[data-baseweb="select"] > div {{ border-radius: 12px; }}
</style>
""", unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# Data + model loading (cached)
# ----------------------------------------------------------------------------
@st.cache_data
def load_data():
    ratings = pd.read_csv("Ratings.csv")
    books = pd.read_csv("Books.csv")
    return ratings, books

@st.cache_resource
def fit_model(_ratings):
    model = KNNWithMeans(k=40)
    model.fit(_ratings)
    return model

ratings, books = load_data()
title_of = dict(zip(books["book_id"], books["title"]))

# ----------------------------------------------------------------------------
# CF + LLM functions
# ----------------------------------------------------------------------------
def get_cf_candidates(model, user_id, n_candidates=N_CANDIDATES):
    book_counts = ratings["book_id"].value_counts()
    popular = set(book_counts[book_counts >= MIN_RATINGS].index)
    seen = set(ratings.loc[ratings["user_id"] == user_id, "book_id"])
    scored = [(bid, model.predict(user_id, bid).est)
              for bid in popular if bid not in seen]
    scored.sort(key=lambda x: -x[1])
    return scored[:n_candidates]

def build_candidate_catalog(candidates):
    rows = []
    for book_id, est in candidates:
        meta = books.loc[books["book_id"] == book_id].iloc[0]
        rows.append({
            "book_id": book_id,
            "title": meta["title"],
            "authors": meta["authors"],
            "year": meta["original_publication_year"],
            "average_rating": meta["average_rating"],
            "cf_score": round(est, 3),
        })
    return pd.DataFrame(rows)

class Pick(BaseModel):
    title: str = Field(description="Exact book title from the candidate list.")
    reason: str = Field(description="One-sentence explanation for this pick.")

def rerank_with_llm(client, catalog, mood, genre, era, top_k=TOP_K):
    candidate_text = "\n".join(
        f"- {row.title} by {row.authors} ({int(row.year)}), avg rating {row.average_rating}"
        for row in catalog.itertuples()
    )
    pref_text = f"Mood: {mood}\nGenre: {genre}\nEra: {era}"
    system_instruction = (
        "You are a book recommender. You will be given a list of candidate books that a "
        "collaborative-filtering model already predicts this user will like, plus the user's "
        "stated preferences. Re-rank the candidates and return the top picks.\n\n"
        "Rules:\n"
        "- Match mood and genre first — these are the primary signals.\n"
        "- Treat era as a soft preference: prefer books from the requested era, but if a book "
        "is a much stronger match on mood and genre, recommend it anyway and note the era "
        "mismatch in your reason.\n"
        "- 'No preference' on any dimension means do not weigh that dimension.\n"
        "- Recommend ONLY books from the candidate list. Do not invent new titles.\n"
        "- Use the exact title as written in the candidate list.\n"
        "- Give a one-sentence reason for each pick that references the user's preferences."
    )
    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=f"User preferences:\n{pref_text}\n\nCandidate books:\n{candidate_text}",
        config={
            "system_instruction": system_instruction,
            "response_mime_type": "application/json",
            "response_schema": list[Pick],
        },
    )
    return response.parsed[:top_k]

# ----------------------------------------------------------------------------
# Sidebar — app-like icon navigation
# ----------------------------------------------------------------------------
st.sidebar.markdown("<h2 style='margin-bottom:0'>Bookworm</h2>", unsafe_allow_html=True)
st.sidebar.caption(f"Reader #{USER_ID}")
st.sidebar.write("")

NAV = {
    "Discover": "🔮  Discover",
    "My Reading List": "📚  Reading List",
    "Tracker": "✍️  Tracker",
    "My Reviews": "⭐  My Reviews",
    "Profile": "⚙️  Profile",
}
for key, label in NAV.items():
    is_active = st.session_state.page == key
    if st.sidebar.button(label, key=f"nav_{key}", use_container_width=True,
                         type="primary" if is_active else "secondary"):
        st.session_state.page = key
        st.rerun()

page = st.session_state.page

# ----------------------------------------------------------------------------
# PAGE: Discover
# ----------------------------------------------------------------------------
if page == "Discover":
    st.title("Find your next read")
    st.write("Answer three quick questions and we'll build you a personalized shortlist.")
    st.write("")

    mood = st.selectbox("What mood are you feeling like?", MOOD_OPTIONS)
    genre = st.selectbox("Any genre calling your name?", GENRE_OPTIONS)
    era = st.selectbox("Old, new, or somewhere in between?", ERA_OPTIONS)
    st.write("")

    if st.button("Build my reading list ✨", type="primary"):
        if not st.session_state.api_key:
            st.warning("Please add your Gemini API key on the Profile page first.")
        else:
            try:
                from google import genai
                client = genai.Client(api_key=st.session_state.api_key)
                model = fit_model(ratings)
                with st.spinner("Finding books you'll love..."):
                    candidates = get_cf_candidates(model, USER_ID)
                    catalog = build_candidate_catalog(candidates)
                    picks = rerank_with_llm(client, catalog, mood, genre, era)
                    # robust title->metadata lookup (normalized to survive whitespace/case drift)
                    def _norm(s):
                        return " ".join(str(s).split()).lower()
                    meta_by_title = {_norm(r["title"]): r for _, r in catalog.iterrows()}

                # Archive previous picks into history before replacing
                if st.session_state.get("last_picks"):
                    prev = {
                        "prefs": st.session_state.get("last_prefs", {}),
                        "picks": st.session_state.last_picks,
                    }
                    st.session_state.recommendation_history = (
                        [prev] + st.session_state.recommendation_history
                    )

                st.session_state.last_prefs = {"mood": mood, "genre": genre, "era": era}
                st.session_state.last_candidates = [
                    {"title": r["title"], "authors": r["authors"], "cf_score": r["cf_score"]}
                    for _, r in catalog.iterrows()
                ]
                st.session_state.last_picks = []
                for p in picks:
                    meta = meta_by_title.get(_norm(p.title))
                    if meta is None:
                        st.session_state.last_picks.append({
                            "book_id": f"llm_{len(st.session_state.last_picks)}",
                            "title": p.title, "authors": "", "reason": p.reason,
                        })
                    else:
                        st.session_state.last_picks.append({
                            "book_id": int(meta["book_id"]), "title": p.title,
                            "authors": meta["authors"], "reason": p.reason,
                        })
                _save_state()
            except Exception as e:
                st.error(f"Something went wrong: {e}")

    if "last_picks" in st.session_state and st.session_state.last_picks:

        if "last_candidates" in st.session_state:
            with st.expander("🔍 See the raw collaborative-filtering pool (top 15)"):
                st.caption("These are the candidates the CF model surfaced, ranked by "
                           "predicted rating. Gemini re-ranks this exact pool — every "
                           "final pick comes from this list, nothing is invented.")
                pool = pd.DataFrame(st.session_state.last_candidates)
                pool.index = range(1, len(pool) + 1)
                pool = pool.rename(columns={"title": "Title", "authors": "Author",
                                            "cf_score": "Predicted rating"})
                st.dataframe(pool, use_container_width=True)

        st.subheader("Your shortlist")
        for i, pick in enumerate(st.session_state.last_picks):
            st.markdown(f"""
            <div class="book-card">
              <div class="book-title">{i+1}. {pick['title']}</div>
              <div class="book-meta">{pick['authors']}</div>
              <div class="book-reason">{pick['reason']}</div>
            </div>
            """, unsafe_allow_html=True)
            if pick["book_id"] in st.session_state.reading_list:
                st.caption("✓ Already on your reading list")
            else:
                if st.button("＋ Add to reading list", key=f"add_{pick['book_id']}"):
                    st.session_state.reading_list[pick["book_id"]] = pick
                    _save_state()
                    st.rerun()

    # Past recommendation sessions — collapsed by default
    if st.session_state.get("recommendation_history"):
        st.write("")
        n = len(st.session_state.recommendation_history)
        with st.expander(f"📜 Past recommendations ({n} previous session{'s' if n > 1 else ''})"):
            for i, session in enumerate(st.session_state.recommendation_history):
                prefs = session.get("prefs", {})
                label_parts = [prefs[k] for k in ("mood", "genre", "era") if prefs.get(k) and prefs[k] != "No preference"]
                st.caption("·  ".join(label_parts) if label_parts else "No preference filters")
                for pick in session.get("picks", []):
                    st.markdown(f"""
                    <div class="book-card">
                      <div class="book-title">{pick['title']}</div>
                      <div class="book-meta">{pick['authors']}</div>
                      <div class="book-reason">{pick['reason']}</div>
                    </div>
                    """, unsafe_allow_html=True)
                if i < n - 1:
                    st.divider()

# ----------------------------------------------------------------------------
# PAGE: My Reading List
# ----------------------------------------------------------------------------
elif page == "My Reading List":
    st.title("My reading list")
    if not st.session_state.reading_list:
        st.info("Your reading list is empty. Head to Discover to generate some picks.")
    else:
        st.write(f"You have {len(st.session_state.reading_list)} book(s) saved.")
        st.write("")
        for bid, book in list(st.session_state.reading_list.items()):
            st.markdown(f"""
            <div class="book-card">
              <div class="book-title">{book['title']}</div>
              <div class="book-meta">{book['authors']}</div>
              <div class="book-reason">{book['reason']}</div>
            </div>
            """, unsafe_allow_html=True)
            c1, c2 = st.columns(2)
            if bid not in st.session_state.tracker:
                if c1.button("📖 Start reading", key=f"start_{bid}"):
                    st.session_state.tracker[bid] = {
                        "title": book["title"], "authors": book["authors"],
                        "start_date": None, "notes": "", "review": "", "rating": 0,
                    }
                    _save_state()
                    st.rerun()
            else:
                c1.caption("📚 In your tracker")
            if c2.button("✕ Remove", key=f"rm_{bid}"):
                del st.session_state.reading_list[bid]
                _save_state()
                st.rerun()

# ----------------------------------------------------------------------------
# PAGE: Tracker
# ----------------------------------------------------------------------------
elif page == "Tracker":
    st.title("Reading tracker")
    if not st.session_state.tracker:
        st.info("Nothing here yet. Move a book from your reading list to start tracking.")
    else:
        for bid, entry in st.session_state.tracker.items():
            with st.expander(f"📚 {entry['title']}", expanded=True):
                st.caption(entry["authors"])
                entry["start_date"] = st.date_input(
                    "Start date", value=entry["start_date"], key=f"date_{bid}")
                entry["notes"] = st.text_area(
                    "Notes", value=entry["notes"], key=f"notes_{bid}",
                    placeholder="Thoughts as you read...")
                entry["rating"] = st.slider(
                    "Your rating", 0, 5, entry["rating"], key=f"rate_{bid}")
                entry["review"] = st.text_area(
                    "Review", value=entry["review"], key=f"review_{bid}",
                    placeholder="Final verdict...")
        _save_state()  # persist notes/dates/ratings on every render

# ----------------------------------------------------------------------------
# PAGE: My Reviews
# ----------------------------------------------------------------------------
elif page == "My Reviews":
    st.title("My past reviews")
    st.write(f"Every rating Reader #{USER_ID} has left so far.")
    hist = ratings[ratings["user_id"] == USER_ID].merge(
        books[["book_id", "title", "authors"]], on="book_id", how="left")
    hist = hist.sort_values("rating", ascending=False)

    c1, c2, c3 = st.columns(3)
    c1.metric("Books rated", len(hist))
    c2.metric("Average rating", f"{hist['rating'].mean():.2f}")
    c3.metric("5-star books", int((hist["rating"] == 5).sum()))

    st.divider()
    show = hist[["title", "authors", "rating"]].rename(
        columns={"title": "Title", "authors": "Author", "rating": "Rating"})
    st.dataframe(show, use_container_width=True, hide_index=True)

# ----------------------------------------------------------------------------
# PAGE: Profile / Settings
# ----------------------------------------------------------------------------
elif page == "Profile":
    st.title("Profile & settings")

    st.subheader("Reader")
    st.write(f"You're browsing as **Reader #{USER_ID}** — a demo account with "
             f"{len(ratings[ratings['user_id']==USER_ID])} ratings on record.")

    st.divider()
    st.subheader("Appearance")
    new_theme = st.selectbox("Color theme", list(THEMES.keys()),
                             index=list(THEMES.keys()).index(st.session_state.theme))
    if new_theme != st.session_state.theme:
        st.session_state.theme = new_theme
        _save_state()
        st.rerun()
    st.caption("Pick the look that suits your mood — the whole app updates instantly.")

    st.divider()
    st.subheader("Gemini API key")
    if st.session_state.api_key_from_secrets:
        st.caption("✓ Key loaded automatically from Streamlit Secrets — no action needed.")
    else:
        key_input = st.text_input("Your key", value=st.session_state.api_key,
                                  type="password",
                                  help="Used at runtime only — never written to disk or code.")
        if key_input != st.session_state.api_key:
            st.session_state.api_key = key_input
            st.rerun()
        if st.session_state.api_key:
            st.caption("✓ A key is set for this session.")
        else:
            st.caption("No key set yet — add one to use the Discover page.")

    st.divider()
    with st.expander("ℹ️ How Bookworm works"):
        st.markdown("""
        **1. Collaborative filtering** — a `KNNWithMeans` model (user-based, 40 neighbors,
        cosine similarity) learns from ~165K ratings and surfaces 15 candidate books for
        the reader. Mean-centering corrects for readers who rate consistently high or low.

        **2. LLM re-ranking** — those 15 candidates are handed to Google's **Gemini 2.5
        Flash-Lite**, which re-ranks them into a top 5 based on the chosen mood, genre, and
        era. The model only reorders the pool — it never invents new books.

        **3. Why two layers?** — CF is reliable but clusters around popular titles. The
        language model adds taste and context, with a one-line reason behind every pick.

        ---
        *Model: Gemini 2.5 Flash-Lite (Google). API key entered at runtime, never stored.*
        """)
