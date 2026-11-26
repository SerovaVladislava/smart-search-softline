"""Сравнение моделей эмбеддингов для смыслового поиска: python scripts/compare_models.py

Для каждой модели (multilingual-e5-small и rubert-tiny2):
* «в составе поиска» — полный движок (лексика + нейросеть) на всех наборах проверок;
* «чистая нейросеть» — ранжирование только по косинусной близости векторов, чтобы сравнить сами модели;
* скорость — кодирование одинаковой выборки карточек и запросов в одних и тех же условиях.
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import openpyxl  # noqa: E402

from smartsearch.config import CACHE, INDEX_PATH, QUERIES_PATH  # noqa: E402
from smartsearch.engine import Engine  # noqa: E402
from smartsearch.evaluation import (DESCRIPTIVE, DESCRIPTIVE_HOLDOUT, DESCRIPTIVE_MORE, EXTRA,  # noqa: E402
                                   _check_group, matches, url_target)
from smartsearch.index import SearchIndex  # noqa: E402
from smartsearch.semantic import MODELS, SemanticIndex, product_text  # noqa: E402


def gold_rows():
    wb = openpyxl.load_workbook(QUERIES_PATH, read_only=True)
    return [(str(q), url) for ws in wb.worksheets for q, url in list(ws.iter_rows(values_only=True))[1:]]


def pure_semantic(sem, ix, eng):
    """Ранжирование только нейросетью: Hit@1 и сколько верных в топ-4."""
    out = {}
    rows = gold_rows()
    g1 = 0
    for q, url in rows:
        vendor, slug = url_target(url)
        top = np.argsort(-sem.sims(q))[:10]
        rank = next((k + 1 for k, i in enumerate(top) if matches({"id": int(i)}, ix, vendor, slug)), None)
        g1 += rank == 1
    out["gold"] = (g1, len(rows))
    for name, group in (("extra", EXTRA), ("descr", DESCRIPTIVE + DESCRIPTIVE_MORE + DESCRIPTIVE_HOLDOUT)):
        ok1 = good4 = 0
        for q, check, _ in group:
            top = np.argsort(-sem.sims(q))[:4]
            cards = [eng.card(int(i), short=False) for i in top]
            good = [bool(check(c, ix)) for c in cards]
            ok1 += good[0]
            good4 += sum(good)
        out[name] = (ok1, len(group), good4, 4 * len(group))
    return out


def speed(sem, ix, n_cards=384):
    texts = [product_text(ix, i, prefix=sem.cfg["passage"]) for i in range(0, len(ix.products), len(ix.products) // n_cards)][:n_cards]
    sem._encode(texts[:16], 160)  # прогрев
    t = time.perf_counter()
    for k in range(0, len(texts), 64):
        sem._encode(texts[k:k + 64], 160)
    per_card = (time.perf_counter() - t) / len(texts)
    qs = [q for q, _, _ in DESCRIPTIVE + DESCRIPTIVE_MORE + DESCRIPTIVE_HOLDOUT]
    t = time.perf_counter()
    for q in qs:
        sem._encode([sem.cfg["query"] + q], 64)
    per_query = (time.perf_counter() - t) / len(qs)
    return per_card * len(ix.products), per_query * 1000


def main():
    ix = SearchIndex.load(INDEX_PATH)
    report = {}
    for kind in ("e5", "rubert-tiny2"):
        cfg = MODELS[kind]
        print(f"\n##### {cfg['hf']}")
        sem = SemanticIndex(CACHE / "models" / cfg["dir"], CACHE, kind=kind)
        sem.build(ix)
        eng = Engine(ix, semantic=sem)
        full_s, q_ms = speed(sem, ix)
        groups = {
            "gold": None,
            "extra": _check_group(eng, EXTRA),
            "descr": _check_group(eng, DESCRIPTIVE + DESCRIPTIVE_MORE + DESCRIPTIVE_HOLDOUT),
        }
        rows = gold_rows()
        g1 = 0
        for q, url in rows:
            vendor, slug = url_target(url)
            items = eng.search(q)["items"]
            g1 += bool(items) and matches(items[0], ix, vendor, slug)
        engine_res = {"gold": (g1, len(rows))}
        for name in ("extra", "descr"):
            g = groups[name]
            engine_res[name] = (sum(e["ok"] for e in g), len(g), sum(e["good4"] for e in g), 4 * len(g))
        pure = pure_semantic(sem, ix, eng)
        size_mb = sum(f.stat().st_size for f in (CACHE / "models" / cfg["dir"]).glob("*") if f.is_file()) / 2 ** 20
        report[kind] = {"engine": engine_res, "pure": pure, "build_s": full_s, "query_ms": q_ms, "size_mb": size_mb,
                        "descr_detail": [(e["query"], e["ok"], e["good4"], e["top"]) for e in groups["descr"]]}
        print(json.dumps({k: v for k, v in report[kind].items() if k != "descr_detail"}, ensure_ascii=False))

    print("\n================ ИТОГ ================")
    a, b = report["e5"], report["rubert-tiny2"]

    def f1(t):
        return f"{t[0]}/{t[1]}"

    def f4(t):
        return f"{t[2]}/{t[3]}"

    rows = [
        ("Размер модели, МБ", f"{a['size_mb']:.0f}", f"{b['size_mb']:.0f}"),
        ("Векторы всего каталога (оценка), с", f"{a['build_s']:.0f}", f"{b['build_s']:.0f}"),
        ("Кодирование запроса, мс", f"{a['query_ms']:.0f}", f"{b['query_ms']:.0f}"),
        ("[поиск] эталон заказчика, топ-1", f1(a["engine"]["gold"]), f1(b["engine"]["gold"])),
        ("[поиск] жаргон/опечатки/намерение, топ-1", f1(a["engine"]["extra"]), f1(b["engine"]["extra"])),
        ("[поиск] описательные (38), топ-1", f1(a["engine"]["descr"]), f1(b["engine"]["descr"])),
        ("[поиск] описательные, верных в топ-4", f4(a["engine"]["descr"]), f4(b["engine"]["descr"])),
        ("[чистая нейросеть] эталон, топ-1", f1(a["pure"]["gold"]), f1(b["pure"]["gold"])),
        ("[чистая нейросеть] жаргон/опечатки, топ-1", f1(a["pure"]["extra"]), f1(b["pure"]["extra"])),
        ("[чистая нейросеть] описательные, топ-1", f1(a["pure"]["descr"]), f1(b["pure"]["descr"])),
        ("[чистая нейросеть] описательные, верных в топ-4", f4(a["pure"]["descr"]), f4(b["pure"]["descr"])),
    ]
    w = max(len(r[0]) for r in rows)
    print(f"{'':{w}}  {'e5-small':>10}  {'rubert-tiny2':>12}")
    for name, x, y in rows:
        print(f"{name:{w}}  {x:>10}  {y:>12}")
    print("\nОписательные запросы в составе поиска (e5 | rubert-tiny2):")
    for (q, ok_a, g_a, top_a), (_, ok_b, g_b, top_b) in zip(a["descr_detail"], b["descr_detail"]):
        print(f"  {'+' if ok_a else '-'}{g_a} | {'+' if ok_b else '-'}{g_b}  {q[:55]:55}  e5: {top_a[:28]!r}  rubert: {top_b[:28]!r}")
    (CACHE / "model_comparison.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
