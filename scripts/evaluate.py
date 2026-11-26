"""Оценка качества поиска: python scripts/evaluate.py [--no-semantic]

1) Эталонная выборка заказчика (data/queries.xlsx): запрос -> целевая страница.
2) Проверки из ТЗ: жаргон, опечатки, раскладка, намерение «оборудование vs ПО».
3) Описательные запросы без названия товара — проверка смыслового (нейросетевого) поиска.
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from smartsearch.config import CACHE, INDEX_PATH, MODEL_DIR, QUERIES_PATH  # noqa: E402
from smartsearch.engine import Engine  # noqa: E402
from smartsearch.evaluation import run_eval  # noqa: E402
from smartsearch.index import SearchIndex  # noqa: E402


def main():
    t = time.time()
    ix = SearchIndex.load(INDEX_PATH)
    semantic = None
    if "--no-semantic" not in sys.argv and MODEL_DIR.exists():
        from smartsearch.semantic import SemanticIndex
        semantic = SemanticIndex(MODEL_DIR, CACHE)
        semantic.build(ix)
    eng = Engine(ix, semantic=semantic)
    print(f"Индекс загружен за {time.time() - t:.1f} c, товаров: {len(ix.products):,}, "
          f"смысловой поиск: {'вкл' if semantic else 'выкл'}")
    r = run_eval(eng, QUERIES_PATH)
    print("\n=== Эталонная выборка заказчика ===")
    for g in r["gold"]:
        mark = "OK " if g["rank"] == 1 else (f"~{g['rank']} " if g["rank"] else "MISS")
        print(f"{mark:5} {g['query']!r:42} -> {g['top'][:60]!r}  ({g['ms']} мс)")
    print(f"\nHit@1 = {r['hit1']:.0%}   Hit@4 = {r['hit4']:.0%}   MRR = {r['mrr']:.2f}   >=4 товаров: {r['min4']:.0%}")
    groups = (("Жаргон, опечатки, раскладка, намерение", "extra"), ("Описательные запросы", "descriptive"),
              ("Описательные: набор для доработки", "descriptive_more"),
              ("Описательные: контрольный набор (под него не подбиралось)", "holdout"))
    for title, key in groups:
        print(f"\n=== {title} ===")
        for e in r[key]:
            print(f"{'OK ' if e['ok'] else 'MISS'} {e['query']!r:30} [{e['expect']}] -> {e['top'][:50]!r} "
                  f"| топ-4 верно: {e['good4']}/4 | {', '.join(e['notes'])}")
        ok = sum(e["ok"] for e in r[key])
        print(f"Первый результат верный: {ok}/{len(r[key])}")


if __name__ == "__main__":
    main()
