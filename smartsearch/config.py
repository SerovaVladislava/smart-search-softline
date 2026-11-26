from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CACHE = ROOT / "cache"
FEED_PATH = DATA / "feed.xml"
QUERIES_PATH = DATA / "queries.xlsx"
COMPETITORS_PATH = DATA / "competitor_prices.csv"
INDEX_PATH = CACHE / "index.pkl"
ANALYTICS_PATH = CACHE / "analytics.db"
WEB = ROOT / "web"
MODEL_DIR = CACHE / "models" / "multilingual-e5-small"
