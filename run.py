"""Запуск умного поиска: python run.py [--port 8010] [--rebuild]

При первом запуске строится индекс из data/feed.xml (~1 мин), затем он берётся из cache/index.pkl.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def main():
    ap = argparse.ArgumentParser(description="Умный поиск store.softline.ru")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8010)
    ap.add_argument("--rebuild", action="store_true", help="перестроить индекс из фида")
    args = ap.parse_args()

    if args.rebuild:
        from smartsearch.config import FEED_PATH, INDEX_PATH
        from smartsearch.index import build_index
        INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
        build_index(FEED_PATH, INDEX_PATH)

    import uvicorn
    print(f"Открой в браузере: http://{args.host}:{args.port}")
    uvicorn.run("smartsearch.server:app", host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
