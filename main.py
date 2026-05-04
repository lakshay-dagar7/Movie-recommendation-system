import os
import pickle
from typing import Optional, List, Dict, Any, Tuple

import numpy as np
import pandas as pd
import httpx
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# =========================
# ENV
# =========================

TMDB_API_KEY = os.getenv("TMDB_API_KEY")

if not TMDB_API_KEY:
    raise RuntimeError(
        "TMDB_API_KEY not found in environment. Set it using: setx TMDB_API_KEY YOUR_KEY"
    )

TMDB_BASE = "https://api.themoviedb.org/3"
TMDB_IMG_500 = "https://image.tmdb.org/t/p/w500"

print("Loaded TMDB_API_KEY:", TMDB_API_KEY[:6], "...")

# =========================
# FASTAPI APP
# =========================

app = FastAPI(title="Movie Recommender API", version="3.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# =========================
# FILE PATHS
# =========================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DF_PATH = os.path.join(BASE_DIR, "df.pkl")
INDICES_PATH = os.path.join(BASE_DIR, "indices.pkl")
TFIDF_MATRIX_PATH = os.path.join(BASE_DIR, "tfidf_matrix.pkl")

df: Optional[pd.DataFrame] = None
indices_obj: Any = None
tfidf_matrix: Any = None

TITLE_TO_IDX: Optional[Dict[str, int]] = None

# =========================
# MODELS
# =========================


class TMDBMovieCard(BaseModel):
    tmdb_id: int
    title: str
    poster_url: Optional[str] = None
    release_date: Optional[str] = None
    vote_average: Optional[float] = None


# =========================
# UTILS
# =========================


def norm_title(t: str):
    return str(t).strip().lower()


def make_img_url(path):
    if not path:
        return None
    return f"{TMDB_IMG_500}{path}"


async def tmdb_get(path: str, params: Dict[str, Any]):

    params["api_key"] = TMDB_API_KEY

    async with httpx.AsyncClient(timeout=20) as client:
        r = await client.get(f"{TMDB_BASE}{path}", params=params)

    if r.status_code != 200:
        raise HTTPException(status_code=500, detail="TMDB API error")

    return r.json()


async def tmdb_cards(results, limit=20):

    out = []

    for m in results[:limit]:
        out.append(
            TMDBMovieCard(
                tmdb_id=int(m["id"]),
                title=m.get("title"),
                poster_url=make_img_url(m.get("poster_path")),
                release_date=m.get("release_date"),
                vote_average=m.get("vote_average"),
            )
        )

    return out


# =========================
# LOAD MODEL FILES
# =========================


@app.on_event("startup")
def load_pickles():
    global df, indices_obj, tfidf_matrix, TITLE_TO_IDX

    with open(DF_PATH, "rb") as f:
        df = pickle.load(f)

    with open(INDICES_PATH, "rb") as f:
        indices_obj = pickle.load(f)

    with open(TFIDF_MATRIX_PATH, "rb") as f:
        tfidf_matrix = pickle.load(f)

    TITLE_TO_IDX = {norm_title(k): int(v) for k, v in indices_obj.items()}

    print("Model files loaded")


# =========================
# ROUTES
# =========================


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/home", response_model=List[TMDBMovieCard])
async def home(category: str = "popular", limit: int = 24):

    if category == "trending":
        data = await tmdb_get("/trending/movie/day", {})
        return await tmdb_cards(data["results"], limit)

    data = await tmdb_get(f"/movie/{category}", {"page": 1})

    return await tmdb_cards(data["results"], limit)


@app.get("/recommend")
def recommend(title: str, top_n: int = 10):

    idx = TITLE_TO_IDX.get(norm_title(title))

    if idx is None:
        raise HTTPException(status_code=404, detail="Movie not found")

    scores = (tfidf_matrix @ tfidf_matrix[idx].T).toarray().ravel()

    order = np.argsort(-scores)

    recs = []

    for i in order:

        if i == idx:
            continue

        recs.append(str(df.iloc[i]["title"]))

        if len(recs) >= top_n:
            break

    return recs