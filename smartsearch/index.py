"""Построение поискового индекса по карточкам товаров.

* BM25 по полям (название, вендор, категория, варианты SKU, описание/параметры) на стеммах;
* символьные n-граммы по фонетическому латинскому ключу — устойчивость к опечаткам и транслиту;
* LSA (TF-IDF + SVD) — «смысловая» близость товаров и запросов;
* дерево категорий с «головными» словами названий — для распознавания намерения запроса.
"""
from __future__ import annotations

import bisect
import math
import pickle
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from .feed import Category, Product, build_products, category_path, parse_feed
from .knowledge import JARGON
from .text import norm, phon, stem, stems, tokens

FIELDS = {"title": 3.0, "vendor": 1.6, "category": 1.3, "variants": 0.7, "extra": 0.35}
K1, B = 1.2, 0.6
INDEX_VERSION = 3

_VENDOR_JUNK = re.compile(
    r"программы и лицензии|corporation|corp\.?|inc\.?|ltd\.?|llc|gmbh|pty|ооо|зао|пао|нпо|нпф|\bао\b|"
    r"software|technologies|technology|solutions|systems|компания|разработка|[«»\"'(),]", re.I)
_PREPS = {"для", "к", "по", "от", "с", "со", "на", "из", "без"}


def vendor_short(v: str) -> str:
    s = _VENDOR_JUNK.sub(" ", v or "")
    return re.sub(r"\s+", " ", s).strip() or (v or "")


def _split(s: str) -> list[str]:
    return s.split()


def head_stems(name: str) -> set[str]:
    """Головная часть названия категории до первого предлога: «Сумки и чехлы для ноутбуков» -> {сумк, чехл}."""
    out = set()
    for t in tokens(name):
        if t in _PREPS:
            break
        out.add(stem(t))
    return out


class SearchIndex:
    def __init__(self, cats: dict[str, Category], products: list[Product]):
        t0 = time.time()
        self.version = INDEX_VERSION
        self.cats = cats
        self.products = products
        n = len(products)
        self.paths = [category_path(cats, p.category_id) for p in products]
        self.path_names = [[cats[c].name for c in path] for path in self.paths]
        self.root = [path[0] if path else "" for path in self.paths]
        self.vendor_short = [vendor_short(p.vendor) for p in products]
        self.import_subst = np.array(
            [p.registry or any("импортозамещ" in nm.lower() or "российск" in nm.lower() for nm in names)
             for p, names in zip(products, self.path_names)], dtype=bool)

        # ---------- поля для BM25 ----------
        field_docs: dict[str, list[list[str]]] = {f: [] for f in FIELDS}
        for i, p in enumerate(products):
            field_docs["title"].append(stems(p.title))
            field_docs["vendor"].append(stems(self.vendor_short[i] + " " + p.vendor_slug.replace("-", " ")))
            field_docs["category"].append(stems(" ".join(self.path_names[i])))
            field_docs["variants"].append(sorted(set(stems(p.variants + " " + p.subtitle))))
            extra = [p.description, p.product_type]
            for k, vals in p.params.items():
                if k not in ("Номер записи в реестре отечественного ПО",):
                    extra.extend(vals[:3])
            if self.import_subst[i]:
                extra.append("импортозамещение российское отечественное реестр")
            field_docs["extra"].append(stems(" ".join(extra)))

        self.vocab: dict[str, int] = {}
        for docs in field_docs.values():
            for d in docs:
                for s in d:
                    if s not in self.vocab:
                        self.vocab[s] = len(self.vocab)
        V = len(self.vocab)
        self.bm25: dict[str, sparse.csr_matrix] = {}
        self.field_bin: dict[str, sparse.csr_matrix] = {}
        for f, docs in field_docs.items():
            rows, cols, vals = [], [], []
            lens = np.array([len(d) for d in docs], dtype=np.float32)
            avg = max(lens.mean(), 1.0)
            df = Counter()
            for d in docs:
                df.update(set(d))
            for i, d in enumerate(docs):
                tf = Counter(d)
                norm_len = K1 * (1 - B + B * lens[i] / avg)
                for s, c in tf.items():
                    idf = math.log(1 + (n - df[s] + 0.5) / (df[s] + 0.5))
                    rows.append(i)
                    cols.append(self.vocab[s])
                    vals.append(idf * c * (K1 + 1) / (c + norm_len))
            m = sparse.csr_matrix((np.array(vals, dtype=np.float32), (rows, cols)), shape=(n, V))
            self.bm25[f] = m.tocsc()
            mb = m.copy()
            mb.data[:] = 1.0
            self.field_bin[f] = mb
        any_bin = sum(self.field_bin.values())
        any_bin.data[:] = 1.0
        title_bin = self.field_bin["title"] + self.field_bin["vendor"]
        title_bin.data[:] = 1.0
        self.any_bin = any_bin.tocsc()
        self.title_bin = title_bin.tocsc()
        self.doc_freq = np.asarray(self.any_bin.sum(axis=0)).ravel()
        del self.field_bin

        # ---------- символьные n-граммы по фонетическому ключу ----------
        self.phon_titles = [phon(p.title + " " + self.vendor_short[i]) for i, p in enumerate(products)]
        self.phon_title_only = [phon(p.title) for p in products]
        self.ngram_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), sublinear_tf=True, dtype=np.float32)
        self.ngram_mat = self.ngram_vec.fit_transform(self.phon_titles)

        # ---------- LSA ----------
        lsa_docs = [" ".join(field_docs["title"][i] * 2 + field_docs["vendor"][i] + field_docs["category"][i]
                             + field_docs["variants"][i] + field_docs["extra"][i]) for i in range(n)]
        self.lsa_vec = TfidfVectorizer(analyzer=_split, min_df=2, sublinear_tf=True, dtype=np.float32)
        X = self.lsa_vec.fit_transform(lsa_docs)
        self.svd = TruncatedSVD(n_components=min(192, X.shape[1] - 1), random_state=42)
        self.lsa_mat = normalize(self.svd.fit_transform(X)).astype(np.float32)

        # ---------- словарь словоформ (опечатки, автодополнение) ----------
        surf = Counter()
        for i, p in enumerate(products):
            surf.update(set(tokens(p.title + " " + p.vendor + " " + p.vendor_slug.replace("-", " ") + " "
                                   + " ".join(self.path_names[i]) + " " + p.variants)))
        for variants, canon in JARGON:
            for v in variants:
                for t in tokens(v):
                    surf[t] += 0  # жаргон считается «известным» словом
        self.surface_df = dict(surf)
        self.surface_sorted = sorted(surf)
        self.phon_sorted = sorted((phon(w), w) for w in surf if len(w) >= 2)
        self.spell_words = [w for w, c in surf.items() if c >= 1 and len(w) >= 3 and not w.isdigit()]
        stem_surface: dict[str, Counter] = defaultdict(Counter)
        for w, c in surf.items():
            stem_surface[stem(w)][w] += c
        self.stem_display = {s: c.most_common(1)[0][0] for s, c in stem_surface.items()}

        # ---------- категории ----------
        self.cat_ids = list(cats)
        self.cat_head = {c: head_stems(cats[c].name) for c in self.cat_ids}
        self.cat_all = {c: set(stems(cats[c].name)) for c in self.cat_ids}
        members: dict[str, list[int]] = defaultdict(list)
        for i, path in enumerate(self.paths):
            for c in path:
                members[c].append(i)
        self.cat_members = {c: np.array(v, dtype=np.int32) for c, v in members.items()}
        self.root_ids = sorted({r for r in self.root if r}, key=lambda r: -len(self.cat_members.get(r, [])))
        self.ptype = np.array([p.product_type for p in products])
        self.available = np.array([p.available for p in products], dtype=bool)
        self.priced = np.array([p.price > 0 for p in products], dtype=bool)
        self.promo = np.array([p.promo_pct > 0 for p in products], dtype=bool)
        self.build_seconds = round(time.time() - t0, 1)

    # ---------- утилиты ----------
    def prefix_words(self, prefix: str, limit: int = 8) -> list[str]:
        prefix = norm(prefix)
        if not prefix:
            return []
        lo = bisect.bisect_left(self.surface_sorted, prefix)
        hi = bisect.bisect_left(self.surface_sorted, prefix + "￿")
        found = self.surface_sorted[lo:hi]
        pp = phon(prefix)
        if len(pp) >= 2:
            lo = bisect.bisect_left(self.phon_sorted, (pp, ""))
            hi = bisect.bisect_left(self.phon_sorted, (pp + "￿", ""))
            found = list(found) + [w for _, w in self.phon_sorted[lo:hi]]
        uniq = list(dict.fromkeys(found))
        uniq.sort(key=lambda w: (-self.surface_df.get(w, 0), len(w)))
        return uniq[:limit]

    def save(self, path: str | Path) -> None:
        with open(path, "wb") as f:
            pickle.dump(self, f, protocol=pickle.HIGHEST_PROTOCOL)

    @staticmethod
    def load(path: str | Path) -> "SearchIndex":
        with open(path, "rb") as f:
            return pickle.load(f)


def build_index(feed_path: str | Path, out_path: str | Path, log=print) -> SearchIndex:
    t = time.time()
    log(f"Читаю фид {feed_path} ...")
    cats, offers = parse_feed(str(feed_path))
    log(f"  SKU: {len(offers):,}, категорий: {len(cats):,} ({time.time() - t:.0f} c)")
    products = build_products(cats, offers)
    log(f"  карточек товаров после группировки SKU: {len(products):,}")
    del offers
    idx = SearchIndex(cats, products)
    log(f"  индекс построен за {idx.build_seconds} c, словарь: {len(idx.vocab):,} стемм")
    idx.save(out_path)
    log(f"Индекс сохранён: {out_path}")
    return idx
