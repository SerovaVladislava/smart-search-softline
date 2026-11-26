"""Сравнение цены с конкурентами.

Источник — CSV data/competitor_prices.csv (заполняется мониторингом цен / выгрузкой из прайс-агрегатора):
    match;competitor;price;source_url;checked_at;demo
* match — подстрока названия товара в каталоге (без учёта регистра) или id оффера;
* demo=1 — демонстрационная строка, в интерфейсе помечается «демо-данные».
Бейдж показывается, только если наша минимальная цена ниже цены конкурента.
"""
from __future__ import annotations

import csv
from pathlib import Path


class CompetitorPrices:
    def __init__(self, path: str | Path):
        self.rows: list[dict] = []
        path = Path(path)
        if path.exists():
            with open(path, encoding="utf-8-sig", newline="") as f:
                for r in csv.DictReader(f, delimiter=";"):
                    try:
                        r["price"] = float(r["price"])
                    except (KeyError, ValueError):
                        continue
                    r["match"] = (r.get("match") or "").strip().lower()
                    r["demo"] = str(r.get("demo", "")).strip() in ("1", "true", "да")
                    if r["match"]:
                        self.rows.append(r)

    def lookup(self, product) -> dict | None:
        if not self.rows or product.price <= 0:
            return None
        title = product.title.lower()
        best = None
        for r in self.rows:
            if r["match"] == title or r["match"] in product.offer_ids:
                if r["price"] > product.price and (best is None or r["price"] < best["price"]):
                    best = r
        if not best:
            return None
        diff = best["price"] - product.price
        pct = round(100 * diff / best["price"])
        return {
            "competitor": best.get("competitor", ""), "their_price": best["price"], "diff": round(diff),
            "pct": pct, "source": best.get("source_url", ""), "checked_at": best.get("checked_at", ""),
            "demo": best["demo"], "text": f"Дешевле на {pct}%, чем у {best.get('competitor', 'конкурента')}",
        }
