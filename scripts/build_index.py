"""Построить поисковый индекс из YML-фида: python scripts/build_index.py [путь_к_фиду]"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from smartsearch.config import FEED_PATH, INDEX_PATH  # noqa: E402
from smartsearch.index import build_index  # noqa: E402

if __name__ == "__main__":
    feed = Path(sys.argv[1]) if len(sys.argv) > 1 else FEED_PATH
    INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    build_index(feed, INDEX_PATH)
