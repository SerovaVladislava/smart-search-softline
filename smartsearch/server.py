"""Веб-сервер умного поиска (FastAPI): API поиска, подсказок, рекомендаций и аналитики + интерфейс."""
from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .analytics import Analytics
from .competitors import CompetitorPrices
from .config import ANALYTICS_PATH, CACHE, COMPETITORS_PATH, FEED_PATH, INDEX_PATH, MODEL_DIR, QUERIES_PATH, WEB
from .engine import Engine
from .evaluation import run_eval
from .index import INDEX_VERSION, SearchIndex, build_index

STATE: dict = {}


def _load_engine() -> Engine:
    CACHE.mkdir(parents=True, exist_ok=True)
    idx = None
    if INDEX_PATH.exists():
        idx = SearchIndex.load(INDEX_PATH)
        if getattr(idx, "version", 0) != INDEX_VERSION:
            idx = None
    if idx is None:
        idx = build_index(FEED_PATH, INDEX_PATH)
    semantic = None
    if os.environ.get("SMARTSEARCH_SEMANTIC", "1") != "0" and MODEL_DIR.exists():
        try:
            from .semantic import SemanticIndex
            semantic = SemanticIndex(MODEL_DIR, CACHE)
            semantic.build(idx)
        except Exception as e:  # без нейросети поиск продолжает работать на лексике
            print(f"Смысловой поиск отключён: {e}")
            semantic = None
    return Engine(idx, competitors=CompetitorPrices(COMPETITORS_PATH), semantic=semantic)


@asynccontextmanager
async def lifespan(app: FastAPI):
    t = time.time()
    STATE["engine"] = _load_engine()
    STATE["analytics"] = Analytics(ANALYTICS_PATH)
    STATE["started"] = time.time()
    print(f"Умный поиск готов: {len(STATE['engine'].idx.products):,} товаров, {time.time() - t:.1f} c")
    yield


app = FastAPI(title="Умный поиск store.softline.ru", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=WEB / "static"), name="static")


def eng() -> Engine:
    return STATE["engine"]


@app.get("/")
def index_page():
    return FileResponse(WEB / "index.html")


@app.get("/analytics")
def analytics_page():
    return FileResponse(WEB / "analytics.html")


@app.get("/api/search")
def api_search(q: str = Query("", max_length=200), root: str | None = None, only_available: bool = False,
               sort: str = "relevance", limit: int = Query(24, ge=4, le=60), log: bool = True):
    if not q.strip():
        raise HTTPException(400, "Пустой запрос")
    res = eng().search(q, limit=limit, root=root or None, only_available=only_available, sort=sort)
    res["search_id"] = STATE["analytics"].log_search(res) if log and not root and sort == "relevance" else None
    return res


@app.get("/api/suggest")
def api_suggest(q: str = Query("", max_length=200)):
    res = eng().suggest(q)
    popular = STATE["analytics"].popular_prefix(q)
    seen = {c.lower() for c in res["completions"]}
    res["popular"] = [p for p in popular if p not in seen]
    return res


class Click(BaseModel):
    search_id: int | None = None
    product_id: int
    position: int = 0
    block: str = "results"


@app.post("/api/click")
def api_click(c: Click):
    STATE["analytics"].log_click(c.search_id, c.product_id, c.position, c.block)
    return {"ok": True}


@app.get("/api/product/{pid}")
def api_product(pid: int):
    e = eng()
    if not 0 <= pid < len(e.idx.products):
        raise HTTPException(404, "Товар не найден")
    return {"product": e.card(pid), "similar": e.similar(pid), "cross_sell": e.cross_sell([pid], exclude={pid}),
            "alternatives": e.alternatives(pid, exclude={pid}), "knowledge": e._knowledge([pid])}


@app.get("/api/analytics")
def api_analytics():
    return STATE["analytics"].report(eng().idx.products)


@app.get("/api/analytics/gaps.csv", response_class=PlainTextResponse)
def api_gaps():
    return PlainTextResponse(STATE["analytics"].gaps_csv(), media_type="text/csv; charset=utf-8",
                             headers={"Content-Disposition": "attachment; filename=catalog_gaps.csv"})


@app.get("/api/eval")
def api_eval():
    return run_eval(eng(), QUERIES_PATH)


@app.get("/api/stats")
def api_stats():
    idx = eng().idx
    return {"products": len(idx.products), "offers": sum(p.n_offers for p in idx.products),
            "categories": len(idx.cats), "vendors": len({p.vendor for p in idx.products}),
            "available": int(idx.available.sum()), "software": int((idx.ptype == "софт").sum()),
            "hardware": int((idx.ptype != "софт").sum()), "semantic": eng().semantic is not None}
