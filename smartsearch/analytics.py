"""Поисковая аналитика: журнал запросов и кликов в SQLite + отчёты для улучшения каталога."""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS searches (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    query TEXT NOT NULL,
    normalized TEXT,
    corrections TEXT,
    intent TEXT,
    n_results INTEGER,
    weak INTEGER,
    top_ids TEXT,
    ms REAL,
    source TEXT
);
CREATE TABLE IF NOT EXISTS clicks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    search_id INTEGER,
    product_id INTEGER,
    position INTEGER,
    block TEXT
);
CREATE INDEX IF NOT EXISTS ix_searches_query ON searches(query);
"""


class Analytics:
    def __init__(self, path: str | Path):
        self.path = str(path)
        self.lock = threading.Lock()
        with self._conn() as c:
            c.executescript(SCHEMA)

    def _conn(self):
        return sqlite3.connect(self.path, timeout=5)

    def log_search(self, res: dict, source: str = "search") -> int:
        u = res["understood"]
        with self.lock, self._conn() as c:
            cur = c.execute(
                "INSERT INTO searches(ts, query, normalized, corrections, intent, n_results, weak, top_ids, ms, source)"
                " VALUES (?,?,?,?,?,?,?,?,?,?)",
                (time.time(), res["query"].strip().lower(), u["normalized"],
                 json.dumps(u["corrections"] + u["synonyms"], ensure_ascii=False),
                 " / ".join(u["intents"][0]["path"]) if u["intents"] else "",
                 res["total"], int(res["weak"] or bool(res.get("missing"))), json.dumps([it["id"] for it in res["items"][:5]]), res["ms"], source))
            return cur.lastrowid

    def log_click(self, search_id: int | None, product_id: int, position: int, block: str = "results") -> None:
        with self.lock, self._conn() as c:
            c.execute("INSERT INTO clicks(ts, search_id, product_id, position, block) VALUES (?,?,?,?,?)",
                      (time.time(), search_id, product_id, position, block))

    def popular_prefix(self, prefix: str, limit: int = 3) -> list[str]:
        prefix = prefix.strip().lower()
        if len(prefix) < 2:
            return []
        with self._conn() as c:
            rows = c.execute(
                "SELECT query, COUNT(*) n FROM searches WHERE query LIKE ? AND weak = 0 GROUP BY query "
                "ORDER BY n DESC LIMIT ?", (prefix + "%", limit)).fetchall()
        return [r[0] for r in rows]

    def report(self, products=None) -> dict:
        with self._conn() as c:
            total = c.execute("SELECT COUNT(*) FROM searches").fetchone()[0]
            weak = c.execute("SELECT COUNT(*) FROM searches WHERE weak = 1").fetchone()[0]
            corrected = c.execute("SELECT COUNT(*) FROM searches WHERE corrections != '[]'").fetchone()[0]
            clicks = c.execute("SELECT COUNT(*) FROM clicks").fetchone()[0]
            with_click = c.execute("SELECT COUNT(DISTINCT search_id) FROM clicks WHERE search_id IS NOT NULL").fetchone()[0]
            avg_ms = c.execute("SELECT AVG(ms) FROM searches").fetchone()[0] or 0
            top = c.execute("SELECT query, COUNT(*) n, AVG(weak) w FROM searches GROUP BY query ORDER BY n DESC LIMIT 20").fetchall()
            gaps = c.execute("SELECT query, COUNT(*) n, MAX(ts) FROM searches WHERE weak = 1 GROUP BY query ORDER BY n DESC LIMIT 30").fetchall()
            fixes = c.execute("SELECT query, normalized, corrections FROM searches WHERE corrections != '[]' ORDER BY ts DESC LIMIT 15").fetchall()
            intents = c.execute("SELECT intent, COUNT(*) n FROM searches WHERE intent != '' GROUP BY intent ORDER BY n DESC LIMIT 10").fetchall()
            by_day = c.execute("SELECT date(ts, 'unixepoch', 'localtime') d, COUNT(*), SUM(weak) FROM searches GROUP BY d ORDER BY d DESC LIMIT 14").fetchall()
            top_clicked = c.execute("SELECT product_id, COUNT(*) n FROM clicks GROUP BY product_id ORDER BY n DESC LIMIT 10").fetchall()
        return {
            "total": total, "weak": weak, "weak_share": round(100 * weak / total, 1) if total else 0,
            "corrected": corrected, "corrected_share": round(100 * corrected / total, 1) if total else 0,
            "clicks": clicks, "ctr": round(100 * with_click / total, 1) if total else 0, "avg_ms": round(avg_ms, 1),
            "top": [{"query": q, "n": n, "weak_share": round(100 * (w or 0))} for q, n, w in top],
            "gaps": [{"query": q, "n": n, "last": time.strftime("%d.%m %H:%M", time.localtime(t))} for q, n, t in gaps],
            "fixes": [{"query": q, "normalized": nm, "changes": json.loads(ch)} for q, nm, ch in fixes],
            "intents": [{"intent": i, "n": n} for i, n in intents],
            "by_day": [{"day": d, "n": n, "weak": w or 0} for d, n, w in reversed(by_day)],
            "top_clicked": [{"id": pid, "n": n, "title": products[pid].title if products and 0 <= pid < len(products) else str(pid)}
                            for pid, n in top_clicked],
        }

    def gaps_csv(self) -> str:
        with self._conn() as c:
            rows = c.execute("SELECT query, COUNT(*) n, MAX(normalized) FROM searches WHERE weak = 1 "
                             "GROUP BY query ORDER BY n DESC").fetchall()
        lines = ["query;count;normalized"] + [f"{q};{n};{nm}" for q, n, nm in rows]
        return "\n".join(lines)
