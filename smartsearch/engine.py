"""Поисковый движок: понимание запроса -> ранжирование -> рекомендации и допродажа."""
from __future__ import annotations

import math
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
from rapidfuzz import fuzz, process
from sklearn.preprocessing import normalize

from .index import FIELDS, SearchIndex
from .knowledge import (CROSS_SELL, HARDWARE_MARKERS, JARGON, MISSING_ALTERNATIVES, SOFTWARE_MARKERS,
                        SOFTWARE_PATTERNS, VENDORS)
from .text import STOPWORDS, is_cyr, layout_swap, norm, phon, stem, tokens

MIN_RESULTS = 4


@dataclass
class Concept:
    """Одно смысловое слово запроса и все его допустимые формы (синонимы, исправления)."""
    text: str
    alts: dict = field(default_factory=dict)      # stem -> вес
    numeric: bool = False


@dataclass
class ParsedQuery:
    raw: str
    text: str = ""
    concepts: list = field(default_factory=list)
    unknown: list = field(default_factory=list)
    corrections: list = field(default_factory=list)   # (было, стало, тип)
    synonyms: list = field(default_factory=list)      # (жаргон, каноническая форма)
    ptype: str | None = None
    intent_cats: dict = field(default_factory=dict)   # cat_id -> вес
    wants_import: bool = False
    expansion_text: str = ""
    sem_text: str = ""                                  # текст для нейросети: исходные слова + раскладка + синонимы
    sem_mode: str | None = None                        # «смысл» — запрос описательный, ведёт нейросеть
    sem_cats: list = field(default_factory=list)
    soft: dict = field(default_factory=dict)          # stem -> вес: усиливают ранжирование, но не обязательны

    def all_stems(self) -> list[str]:
        out = []
        for c in self.concepts:
            out.extend(c.alts)
        return out + list(self.soft)


class Engine:
    def __init__(self, idx: SearchIndex, competitors=None, semantic=None):
        self.idx = idx
        self.competitors = competitors
        self.semantic = semantic          # SemanticIndex (эмбеддинги e5) или None
        self.jargon: dict[str, str] = {}
        self.jargon_stem: dict[str, str] = {}
        for variants, canon in JARGON:
            for v in variants:
                self.jargon[" ".join(tokens(v))] = canon
                self.jargon_stem.setdefault(" ".join(stem(t) for t in tokens(v)), canon)
        self.jargon_max = max(len(k.split()) for k in self.jargon)
        self.spell_words = sorted(set(idx.spell_words) | {k for k in self.jargon if " " not in k and len(k) >= 4})
        self.sw_patterns = [re.compile(p) for p in SOFTWARE_PATTERNS]
        # инвертированный индекс «стемма -> категории» для распознавания намерения
        self.cat_by_head: dict[str, set] = {}
        self.cat_by_all: dict[str, set] = {}
        for c in idx.cat_ids:
            for s in idx.cat_head[c]:
                self.cat_by_head.setdefault(s, set()).add(c)
            for s in idx.cat_all[c]:
                self.cat_by_all.setdefault(s, set()).add(c)
        self.cat_type = {}
        for c, mem in idx.cat_members.items():
            cnt = Counter(idx.ptype[mem].tolist())
            self.cat_type[c] = cnt.most_common(1)[0][0] if cnt else ""
        self.stem_prefix_cache: dict[str, list[str]] = {}
        self.popularity = np.minimum(1.0, np.log1p([p.n_offers for p in idx.products]) / math.log1p(500)).astype(np.float32)
        self._cache: dict[str, list[int]] = {}

    # ------------------------------------------------------------------ понимание запроса
    def _known(self, t: str) -> bool:
        return (t in self.idx.surface_df or t in self.jargon or t in STOPWORDS or t.isdigit()
                or (len(t) >= 5 and (stem(t) in self.idx.vocab or stem(t) in self.jargon_stem)))

    def _spell(self, t: str) -> str | None:
        # короткие слова («найти», «ютуба», «дыры») чаще просто отсутствуют в каталоге, чем написаны с ошибкой
        if len(t) <= 5 or t.isdigit():
            return None
        cutoff = 82 if len(t) <= 8 else 76
        cands = process.extract(t, self.spell_words, scorer=fuzz.ratio, limit=6, score_cutoff=cutoff)
        if not cands:
            return None
        best = max(cands, key=lambda c: c[1] + 2.5 * math.log1p(self.idx.surface_df.get(c[0], 3)))[0]
        # «небольшой» -> «большой», «хранить» -> «сохранить» — это другое слово, а не опечатка
        if (best in t or t in best) and abs(len(best) - len(t)) >= 2:
            return None
        # «проводить» -> «проводки»: общая основа, другое окончание — словоформа, а не опечатка
        k = 0
        while k < min(len(best), len(t)) and best[k] == t[k]:
            k += 1
        if is_cyr(t) and k >= 5 and k >= min(len(best), len(t)) - 3 and stem(best) != stem(t):
            return None
        return best

    def _split_word(self, t: str) -> list[str] | None:
        if len(t) < 6:
            return None
        best, best_df = None, 0
        for k in range(3, len(t) - 2):
            a, b = t[:k], t[k:]
            da, db = self.idx.surface_df.get(a, 0), self.idx.surface_df.get(b, 0)
            if da and db and min(da, db) > best_df:
                best, best_df = [a, b], min(da, db)
        return best

    def _vocab_ids(self, stems_w: dict) -> dict:
        return {self.idx.vocab[s]: w for s, w in stems_w.items() if s in self.idx.vocab}

    def parse(self, q: str) -> ParsedQuery:
        pq = ParsedQuery(raw=q)
        low = norm(q)
        toks = tokens(low)
        # 1) раскладка, склейка букв и цифр, опечатки
        fixed: list[str] = []
        sem_words: list[str] = []
        for t in toks:
            n_fixed, n_corr = len(fixed), len(pq.corrections)
            self._fix_token(t, fixed, pq)
            layout = len(pq.corrections) > n_corr and "раскладка" in pq.corrections[-1][2]
            # нейросеть видит исходное слово; заменяем только явную ошибку раскладки
            sem_words.extend(fixed[n_fixed:] if layout else [t])
        return self._parse_rest(q, low, fixed, sem_words, pq)

    def _fix_token(self, t: str, fixed: list, pq: ParsedQuery) -> None:
        if self._known(t):
            fixed.append(t)
            return
        sw = layout_swap(t)
        if sw:
            sw_toks = tokens(sw)
            # «дыры» -> «lhs»: короткая замена раскладки слишком легко даёт случайное «известное» слово
            if sw_toks and all(self._known(x) and len(x) >= 4 for x in sw_toks):
                pq.corrections.append((t, " ".join(sw_toks), "раскладка"))
                fixed.extend(sw_toks)
                return
        parts = re.findall(r"[a-zа-я]+|\d+(?:[.,]\d+)*", t)
        if len(parts) > 1 and all(self._known(x) for x in parts):
            fixed.extend(parts)
            return
        split = self._split_word(t)
        if split:
            pq.corrections.append((t, " ".join(split), "разбиение"))
            fixed.extend(split)
            return
        sp = self._spell(t)
        if not sp and sw:
            sp2 = self._spell(sw)
            if sp2:
                pq.corrections.append((t, sp2, "раскладка + опечатка"))
                fixed.append(sp2)
                return
        if sp and sp != t:
            pq.corrections.append((t, sp, "опечатка"))
            fixed.append(sp)
        else:
            fixed.append(t)

    def _parse_rest(self, q: str, low: str, fixed: list, sem_words: list, pq: ParsedQuery) -> ParsedQuery:
        pq.text = " ".join(fixed)

        # 2) намерение «ПО» / «оборудование»
        has_sw = any(rx.search(low) for rx in self.sw_patterns) or bool(re.search(r"\bПО\b", q)) or \
            any(t in SOFTWARE_MARKERS and t != "по" for t in fixed)
        has_hw = any(t in HARDWARE_MARKERS for t in fixed)
        if has_sw and not has_hw:
            pq.ptype = "софт"
        elif has_hw and not has_sw:
            pq.ptype = "электроника"

        # 3) смысловые слова (концепты)
        content = [t for t in fixed if t not in STOPWORDS]
        if pq.ptype == "софт" and (re.search(r"\bПО\b", q) or re.search(r"\bпо\s+(для|на)\b", low)):
            content.append("по")
        concepts = [Concept(text=t, alts={stem(t): 0.6 if t.isdigit() else 1.0}, numeric=t.isdigit()) for t in content]
        pos_of = {}
        ci = 0
        for i, t in enumerate(fixed):
            if t not in STOPWORDS:
                pos_of[i] = ci
                ci += 1

        # 4) жаргон и синонимы: n-граммы по исходным позициям (по словоформе и по стемме)
        i = 0
        rewritten: list[str] = []
        while i < len(fixed):
            matched = False
            for n in range(min(self.jargon_max, len(fixed) - i), 0, -1):
                seg = fixed[i:i + n]
                key = " ".join(seg)
                canon = self.jargon.get(key) or self.jargon_stem.get(" ".join(stem(t) for t in seg))
                if canon:
                    targets = [pos_of[j] for j in range(i, i + n) if j in pos_of]
                    if not targets:
                        break
                    if canon.split("|")[0] != key:
                        pq.synonyms.append((key, canon.replace("|", " / ")))
                    self._apply_synonym(concepts, targets, seg, canon, pq.soft)
                    rewritten.append(canon.split("|")[0])
                    i += n
                    matched = True
                    break
            if not matched:
                rewritten.append(fixed[i])
                i += 1
        # склейка соседних слов: «крипто про» -> «криптопро»
        for a, b in zip(range(len(concepts)), range(1, len(concepts))):
            j = concepts[a].text + concepts[b].text
            if self.idx.surface_df.get(j):
                concepts[a].alts.setdefault(stem(j), 0.8)
                concepts[b].alts.setdefault(stem(j), 0.8)

        pq.concepts = [c for c in concepts if any(s in self.idx.vocab for s in c.alts)]
        pq.unknown = [c.text for c in concepts if not any(s in self.idx.vocab for s in c.alts)]
        pq.wants_import = any("импортозамещ" in s for c in pq.concepts for s in c.alts)
        pq.expansion_text = " ".join(t for t in rewritten if t not in STOPWORDS)
        extra = [canon.split(" / ")[0] for _, canon in pq.synonyms]
        pq.sem_text = " ".join(sem_words + extra)

        # 5) намерение по дереву категорий
        pq.intent_cats = self._intent(pq)
        return pq

    @staticmethod
    def _apply_synonym(concepts, targets, seg, canon, soft):
        src = {stem(t) for t in seg}
        for alt in canon.split("|"):
            cs = [stem(t) for t in tokens(alt) if t not in STOPWORDS]
            if not cs:
                continue
            if len(targets) == 1:
                c = concepts[targets[0]]
                if any(x in src for x in cs):          # «365» -> «microsoft 365»: само слово остаётся обязательным
                    rest = [x for x in cs if x not in src]
                else:                                  # «астра» -> «astra» (обязательно) + «linux» (усиление)
                    c.alts.setdefault(cs[0], 0.85)
                    rest = cs[1:]
                for x in rest:
                    soft[x] = max(soft.get(x, 0), 0.45)
            elif len(cs) == 1:
                for t in targets:
                    concepts[t].alts.setdefault(cs[0], 0.85)
            else:                                      # «астра линукс» -> «astra linux»: по позициям
                for k, x in enumerate(cs):
                    if k < len(targets):
                        concepts[targets[k]].alts.setdefault(x, 0.85)
                    else:
                        soft[x] = max(soft.get(x, 0), 0.45)

    def _intent(self, pq: ParsedQuery) -> dict:
        if not pq.concepts:
            return {}
        n = len(pq.concepts)
        cand: dict[str, float] = {}
        head_hits: dict[str, float] = Counter()
        all_hits: dict[str, float] = Counter()
        for c in pq.concepts:
            hc, ac = set(), set()
            for s in c.alts:
                if len(s) < 3 and s != "по":
                    continue
                hc |= self.cat_by_head.get(s, set())
                ac |= self.cat_by_all.get(s, set())
            for cat in hc:
                head_hits[cat] += 1
            for cat in ac - hc:
                all_hits[cat] += 0.35
        for cat in set(head_hits) | set(all_hits):
            cov = (head_hits.get(cat, 0) + all_hits.get(cat, 0)) / n
            if cov < 0.5:
                continue
            if pq.ptype and self.cat_type.get(cat) and self.cat_type[cat] != pq.ptype:
                continue
            size = len(self.idx.cat_members.get(cat, ()))
            w = cov ** 2 * min(1.0, math.log1p(size) / math.log1p(150))
            if w > 0.05:
                cand[cat] = w
        top = sorted(cand.items(), key=lambda x: -x[1])[:10]
        return dict(top)

    # ------------------------------------------------------------------ ранжирование
    def _semantic(self, pq: ParsedQuery):
        """Смысловая близость запроса к карточкам (0..1), нормированная относительно медианы каталога."""
        if self.semantic is None or not re.search(r"[a-zа-я0-9]", pq.sem_text or pq.text or ""):
            return None
        sims = self.semantic.sims(pq.sem_text or pq.text)
        mid = float(np.partition(sims, len(sims) // 2)[len(sims) // 2])
        top = float(sims.max())
        return np.clip((sims - mid) / max(top - mid, 1e-6), 0, 1) ** 2

    def _sem_categories(self, sem: np.ndarray, k: int = 40) -> list[str]:
        """Какие разделы каталога нейросеть считает ответом на запрос (голосование топ-k карточек)."""
        idx = self.idx
        top = np.argpartition(-sem, k)[:k]
        votes: Counter = Counter()
        for i in top:
            if idx.paths[i]:
                votes[idx.paths[i][-1]] += float(sem[i])
        total = sum(votes.values()) or 1
        return [c for c, v in votes.most_common(3) if v / total >= 0.2]

    def _score(self, pq: ParsedQuery, phon_q: str | None = None, use_lsa: bool = True, use_sem: bool = False):
        idx = self.idx
        n = len(idx.products)
        sem = self._semantic(pq) if use_sem else None
        if not pq.concepts:
            if sem is None:
                return None
            # ни одного слова из словаря каталога — запрос целиком понимает нейросеть
            pq.sem_mode = "смысл"
            pq.sem_cats = self._sem_categories(sem)
            zeros = np.zeros(n, dtype=np.float32)
            s = 0.9 * sem + 0.07 * idx.available + 0.04 * idx.priced + 0.04 * self.popularity
            return s.astype(np.float32), zeros, zeros
        qw: dict[str, float] = dict(pq.soft)
        for c in pq.concepts:
            for s, w in c.alts.items():
                qw[s] = max(qw.get(s, 0), w)
        ids = self._vocab_ids(qw)
        cols = np.array(list(ids.keys()), dtype=np.int64)
        wts = np.array(list(ids.values()), dtype=np.float32)
        bm = np.zeros(n, dtype=np.float32)
        for f, fw in FIELDS.items():
            bm += fw * np.asarray(idx.bm25[f][:, cols] @ wts).ravel()
        cov = np.zeros(n, dtype=np.float32)
        tcov = np.zeros(n, dtype=np.float32)
        denom = 0.0
        for c in pq.concepts:
            ccols = [idx.vocab[s] for s in c.alts if s in idx.vocab]
            w = 0.5 if c.numeric else 1.0
            denom += w
            cov += w * (np.asarray(idx.any_bin[:, ccols].sum(axis=1)).ravel() > 0)
            tcov += w * (np.asarray(idx.title_bin[:, ccols].sum(axis=1)).ravel() > 0)
        cov /= denom
        tcov /= denom
        bm_n = bm / (bm.max() + 1e-9) * min(1.0, float(cov.max()))

        pq_phon = phon_q if phon_q is not None else phon(pq.text)
        ng = np.zeros(n, dtype=np.float32)
        if pq_phon:
            qv = idx.ngram_vec.transform([pq_phon])
            ng = np.asarray((idx.ngram_mat @ qv.T).todense()).ravel()
        if pq.synonyms and phon_q is None and pq.expansion_text:
            qv2 = idx.ngram_vec.transform([phon(pq.expansion_text)])
            ng = np.maximum(ng, 0.9 * np.asarray((idx.ngram_mat @ qv2.T).todense()).ravel())

        ls = np.zeros(n, dtype=np.float32)
        if use_lsa:
            v = idx.lsa_vec.transform([" ".join(pq.all_stems())])
            if v.nnz:
                z = normalize(idx.svd.transform(v))
                ls = np.maximum(0, idx.lsa_mat @ z.ravel().astype(np.float32))

        intent = np.zeros(n, dtype=np.float32)
        for cat, w in pq.intent_cats.items():
            mem = idx.cat_members.get(cat)
            if mem is not None:
                intent[mem] += w
        intent = np.minimum(intent, 1.2)

        base = 0.42 * bm_n + 0.12 * tcov + 0.30 * ng + 0.10 * ls + 0.45 * intent
        s = (base * (0.55 + 0.45 * cov) + 0.25 * cov
             + 0.07 * idx.available + 0.04 * idx.priced + 0.02 * idx.promo + 0.04 * self.popularity
             - 0.06 * (~idx.available & ~idx.priced))
        if pq.ptype:
            s += np.where(idx.ptype == pq.ptype, 0.18, -0.12)
        if pq.wants_import:
            s += 0.2 * idx.import_subst
        if sem is not None:
            # короткий точный запрос — решает лексика; описательный («чем защитить компьютеры от вирусов») — смысл
            n_words = len(pq.concepts) + len(pq.unknown)
            cov_max = float(cov.max())
            # слова запроса не складываются в название ни одного товара — значит, человек описывает задачу
            tcov_max = float(tcov.max())
            descriptive = (bool(pq.unknown) or cov_max < 0.6 or (n_words >= 3 and cov_max < 0.8)
                           or (n_words >= 3 and tcov_max < 0.75 and not pq.synonyms))
            if descriptive:
                pq.sem_mode = "смысл"
                pq.sem_cats = self._sem_categories(sem)
            if not descriptive:
                s = s + 0.2 * sem
            elif pq.synonyms:   # словарь уже распознал задачу («подписывать документы» -> ЭП) — лексике доверяем больше
                s = 0.8 * s + 0.7 * sem
            else:
                s = 0.55 * s + 0.95 * sem
        # точное совпадение названия
        top = np.argpartition(-s, min(300, n - 1))[:300]
        for i in top:
            t = idx.phon_title_only[i]
            if t == pq_phon:
                s[i] += 0.22
            elif pq_phon and t.startswith(pq_phon + " "):
                s[i] += 0.08
        return s, cov, ng

    # ------------------------------------------------------------------ публичный API
    def search(self, q: str, limit: int = 24, root: str | None = None, only_available: bool = False,
               sort: str = "relevance") -> dict:
        t0 = time.perf_counter()
        idx = self.idx
        pq = self.parse(q)
        res = self._score(pq, use_sem=True)
        weak = True
        fallback = False
        facets = []
        if res is None:
            order = self._popular(pq)
            fallback = True
            scores = None
        else:
            s, cov, ng = res
            smax = float(s.max())
            thr = max(0.3, 0.5 * smax)
            weak = smax < 0.5 or (float(cov.max()) < 0.5 and float(ng.max()) < 0.45)
            if pq.sem_mode:
                weak = smax < 0.6
            cand = np.where(s >= thr)[0]
            cand = cand[np.argsort(-s[cand])][:400]
            facets = self._facets(cand)
            mask = np.ones(len(cand), dtype=bool)
            if root:
                mask &= np.array([idx.root[i] == root for i in cand], dtype=bool)
            if only_available:
                mask &= idx.available[cand]
            cand = cand[mask]
            order = [int(i) for i in cand]
            scores = s
            if sort == "price_asc":
                order.sort(key=lambda i: (idx.products[i].price <= 0, idx.products[i].price))
            elif sort == "price_desc":
                order.sort(key=lambda i: -idx.products[i].price)
        order, more = self._collapse(order)
        missing = self._missing(pq, order[:3])
        if len(order) < MIN_RESULTS:  # требование ТЗ: в ответе не менее 4 товаров
            have = set(order)
            pool = [it["id"] for it in missing["items"]] if missing else []      # сначала — замены отсутствующего
            pool += [int(i) for i in np.argsort(-scores)[:3000]] if scores is not None else self._popular(pq)
            pool = [i for i in pool if i not in have and (not root or idx.root[i] == root)
                    and (not only_available or idx.available[i])]
            order, more = self._collapse(order + pool[:200])
            order = order[:max(MIN_RESULTS, len(have))]
            fallback = fallback or weak or bool(missing)
        total = len(order)
        items = []
        for i in order[:limit]:
            card = self.card(i, float(scores[i]) if scores is not None else 0.0)
            if more.get(i):
                n_more, min_price = more[i]
                card["more"] = n_more
                if min_price and (not card["price"] or min_price < card["price"]):
                    card["price"] = min_price
                    card["variants"] = max(card["variants"], 2)
            items.append(card)
        top_ids = order[:3]
        alternatives = [] if missing or not top_ids else self.alternatives(top_ids[0], exclude=set(order[:limit]))
        out = {
            "query": q,
            "understood": self._explain(pq),
            "total": total,
            "items": items,
            "facets": facets,
            "weak": bool(weak),
            "fallback": bool(fallback),
            "missing": missing,
            "knowledge": self._knowledge(top_ids),
            "cross_sell": self.cross_sell(top_ids, exclude=set(order[:limit])) if top_ids else [],
            "alternatives": alternatives,
            "ms": round((time.perf_counter() - t0) * 1000, 1),
        }
        return out

    def _collapse(self, order: list[int]):
        """Одинаковые названия (конфигурации одной модели) — одной карточкой «ещё N конфигураций»."""
        idx = self.idx
        first: dict = {}
        out, more = [], {}
        for i in order:
            key = (idx.products[i].title.lower(), idx.products[i].vendor_slug)
            if key in first:
                f = first[key]
                n, mp = more.get(f, (0, 0.0))
                pr = idx.products[i].price
                more[f] = (n + 1, min([x for x in (mp, pr) if x > 0], default=0.0))
                continue
            first[key] = i
            out.append(i)
        return out, more

    def suggest(self, q: str, n_products: int = 5) -> dict:
        """Подсказки во время ввода: дополнения запроса + товары с ценами и акциями."""
        t0 = time.perf_counter()
        idx = self.idx
        low = norm(q)
        toks = tokens(low)
        if not toks:
            return {"query": q, "completions": [], "products": [], "categories": []}
        partial = not low.endswith(" ")
        last = toks[-1] if partial else None
        head = " ".join(toks[:-1]) if partial else " ".join(toks)
        pq = self.parse(head) if head else ParsedQuery(raw="")
        if last:
            words = idx.prefix_words(last, 8)
            sw = layout_swap(last)
            if not words and sw:
                words = idx.prefix_words(sw, 8)
            jarg = [k for k in self.jargon if k.startswith(last) and len(last) >= 2][:4]
            alts: dict[str, float] = {}
            for w in words:
                alts.setdefault(stem(w), 0.9)
            for k in jarg:
                for t in tokens(self.jargon[k]):
                    if t not in STOPWORDS:
                        alts.setdefault(stem(t), 0.85)
            if last in self.jargon or (len(last) >= 4 and not words):
                full = self.parse(last)
                for c in full.concepts:
                    alts.update({k: v for k, v in c.alts.items() if k not in alts})
            alts = {k: v for k, v in alts.items() if k in idx.vocab}
            if alts:
                pq.concepts.append(Concept(text=last, alts=alts))
            pq.text = (head + " " + (words[0] if words else last)).strip()
            pq.intent_cats = self._intent(pq)
        res = self._score(pq, phon_q=phon(pq.text), use_lsa=False)
        products, completions, cats = [], [], []
        if res is not None:
            s, cov, ng = res
            top = np.argsort(-s)[:40]
            top = [i for i in top if s[i] > 0.25]
            top, _ = self._collapse(top)
            products = [self.card(i, float(s[i]), short=True) for i in top[:n_products]]
            shown = {idx.products[i].title.lower() for i in top[:n_products]}
            seen = set(shown)
            if last:  # полные формы слова, которое сейчас вводится
                for w in idx.prefix_words(last, 3):
                    cand = (head + " " + w).strip()
                    if w != last and cand.lower() not in seen:
                        seen.add(cand.lower())
                        completions.append(cand)
            # основные продуктовые линейки среди релевантных (больше SKU — шире линейка)
            lines = sorted(top[:30], key=lambda i: -(self.popularity[i] + 0.5 * idx.available[i] + float(s[i])))
            for i in lines:
                t = idx.products[i].title
                if t.lower() not in seen and len(t) < 60:
                    seen.add(t.lower())
                    completions.append(t)
                if len(completions) >= 6:
                    break
            for cat, w in sorted(pq.intent_cats.items(), key=lambda x: -x[1])[:3]:
                if len(idx.cat_members.get(cat, ())) >= 3:
                    cats.append({"id": cat, "name": idx.cats[cat].name, "count": int(len(idx.cat_members[cat]))})
        return {"query": q, "completions": completions, "products": products, "categories": cats[:2],
                "ms": round((time.perf_counter() - t0) * 1000, 1)}

    # ------------------------------------------------------------------ допродажа и рекомендации
    def _quick(self, q: str, k: int = 3) -> list[int]:
        if q in self._cache:
            return self._cache[q]
        pq = self.parse(q)
        res = self._score(pq, use_lsa=False)
        out: list[int] = []
        if res is not None:
            s, cov, _ = res
            ok = (s > 0.45) & self.idx.available & self.idx.priced & (cov >= 0.75)
            cand = np.where(ok)[0]
            out = cand[np.argsort(-s[cand])][:k].tolist()
        self._cache[q] = out
        return out

    def cross_sell(self, top_ids: list[int], exclude: set, limit: int = 6) -> list[dict]:
        idx = self.idx
        anchor = top_ids[0]
        path = " / ".join(idx.path_names[anchor]).lower() + " " + idx.products[anchor].vendor_slug
        rules = [r for r in CROSS_SELL if any(w in path for w in r["when"])]
        out, used = [], set(exclude)
        anchor_vendor = idx.products[anchor].vendor_slug
        for r in rules:
            for label, q in r["offer"]:
                for i in self._quick(q):
                    if i in used or idx.products[i].group_id == idx.products[anchor].group_id:
                        continue
                    if idx.paths[i][-1:] == idx.paths[anchor][-1:] and idx.products[i].vendor_slug == anchor_vendor:
                        continue
                    used.add(i)
                    card = self.card(i, 0.0, short=True)
                    card["reason"] = label
                    out.append(card)
                    break
                if len(out) >= limit:
                    return out
        if len(out) < 4:  # добираем товарами того же вендора из других категорий
            same_vendor = [i for i, p in enumerate(idx.products)
                           if p.vendor_slug == anchor_vendor and i not in used and p.available and p.price > 0
                           and idx.paths[i][-1:] != idx.paths[anchor][-1:]]
            same_vendor.sort(key=lambda i: -float(idx.lsa_mat[i] @ idx.lsa_mat[anchor]))
            for i in same_vendor[: limit - len(out)]:
                card = self.card(i, 0.0, short=True)
                card["reason"] = "Решение того же вендора"
                out.append(card)
        return out

    def alternatives(self, anchor: int, exclude: set, limit: int = 4) -> list[dict]:
        """Аналоги: та же категория, другой производитель, ближе всего по смыслу (LSA)."""
        idx = self.idx
        path = idx.paths[anchor]
        vendor = idx.products[anchor].vendor_slug
        for depth in range(len(path) - 1, -1, -1):
            mem = idx.cat_members.get(path[depth])
            if mem is None:
                continue
            mem = mem[(idx.available[mem]) & (idx.priced[mem])]
            mem = np.array([i for i in mem if idx.products[i].vendor_slug != vendor and i not in exclude])
            if len(mem) >= 2 or depth == 0:
                if not len(mem):
                    return []
                sims = idx.lsa_mat[mem] @ idx.lsa_mat[anchor]
                order = mem[np.argsort(-sims)]
                out, seen_vendors = [], set()
                for i in order:
                    v = idx.products[i].vendor_slug
                    if v in seen_vendors:
                        continue
                    seen_vendors.add(v)
                    card = self.card(int(i), 0.0, short=True)
                    card["reason"] = "Аналог от " + idx.vendor_short[i]
                    out.append(card)
                    if len(out) >= limit:
                        break
                return out
        return []

    def similar(self, pid: int, limit: int = 8) -> list[dict]:
        idx = self.idx
        sims = idx.lsa_mat @ idx.lsa_mat[pid]
        sims[pid] = -1
        sims = sims + 0.05 * idx.available
        order = np.argsort(-sims)[:limit]
        return [self.card(int(i), float(sims[i]), short=True) for i in order]

    def _missing(self, pq: ParsedQuery, top_ids: list[int]) -> dict | None:
        idx = self.idx
        words = {c.text for c in pq.concepts} | set(pq.unknown) | {canon for _, canon in pq.synonyms}
        for key, alts in MISSING_ALTERNATIVES.items():
            if key in words or any(phon(w) == phon(key) for w in words):
                hits = [i for i in top_ids if phon(key) in idx.phon_titles[i]]
                if hits and any(idx.products[i].available and idx.products[i].price > 0 for i in hits):
                    return None
                items, seen, titles = [], set(top_ids), set()
                for q in alts:
                    for i in self._quick(q, 2):
                        t = idx.products[i].title.lower()
                        if i not in seen and t not in titles:
                            seen.add(i)
                            titles.add(t)
                            items.append(self.card(i, 0.0, short=True))
                return {"product": key, "reason": "нет в наличии" if hits else "нет в каталоге", "items": items[:4]}
        return None

    def _knowledge(self, top_ids: list[int]) -> dict | None:
        idx = self.idx
        for i in top_ids[:2]:
            p = idx.products[i]
            hay = (p.vendor + " " + p.vendor_slug).lower()
            for v in VENDORS:
                if any(m in hay for m in v["match"]):
                    return {**{k: v[k] for k in ("name", "site", "about", "tags")}, "source": v["site"]}
        return None

    def _facets(self, cand: np.ndarray) -> list[dict]:
        cnt = Counter(self.idx.root[i] for i in cand)
        return [{"id": r, "name": self.idx.cats[r].name, "count": c} for r, c in cnt.most_common(8) if r]

    def _popular(self, pq: ParsedQuery) -> list[int]:
        idx = self.idx
        pool = np.where(idx.available & idx.priced)[0]
        if pq.intent_cats:
            cat = max(pq.intent_cats, key=pq.intent_cats.get)
            mem = idx.cat_members.get(cat)
            if mem is not None and len(mem):
                pool = mem[idx.available[mem] & idx.priced[mem]] if (idx.available[mem] & idx.priced[mem]).any() else mem
        order = pool[np.argsort(-self.popularity[pool])]
        return order[:24].tolist()

    def _explain(self, pq: ParsedQuery) -> dict:
        idx = self.idx
        intents = []
        for cat, w in sorted(pq.intent_cats.items(), key=lambda x: -x[1])[:3]:
            path = [idx.cats[c].name for c in self._cat_path(cat)]
            intents.append({"id": cat, "path": path, "weight": round(w, 2)})
        semantic = [{"id": c, "path": [idx.cats[x].name for x in self._cat_path(c)]} for c in pq.sem_cats]
        if pq.sem_mode and not intents:
            intents = [{**s, "weight": 0.0, "semantic": True} for s in semantic[:2]]
        return {
            "semantic": bool(pq.sem_mode),
            "semantic_intents": semantic,
            "normalized": pq.text,
            "corrections": [{"from": a, "to": b, "kind": k} for a, b, k in pq.corrections],
            "synonyms": [{"from": a, "to": b} for a, b in pq.synonyms],
            "ptype": {"софт": "программное обеспечение", "электроника": "оборудование"}.get(pq.ptype or "", None),
            "intents": intents,
            "unknown": pq.unknown,
            "import": pq.wants_import,
        }

    def _cat_path(self, cat: str) -> list[str]:
        out, seen = [], set()
        while cat and cat in self.idx.cats and cat not in seen:
            seen.add(cat)
            out.append(cat)
            cat = self.idx.cats[cat].parent
        return list(reversed(out))

    # ------------------------------------------------------------------ сериализация
    def card(self, i: int, score: float = 0.0, short: bool = False) -> dict:
        idx = self.idx
        p = idx.products[i]
        badges = []
        if p.promo_pct:
            badges.append({"kind": "promo", "text": f"Акция −{p.promo_pct}%"})
        if idx.import_subst[i]:
            badges.append({"kind": "ru", "text": "Импортозамещение"})
        comp = self.competitors.lookup(p) if self.competitors else None
        if comp:
            badges.append({"kind": "price", "text": comp["text"]})
        d = {
            "id": int(i), "title": p.title, "subtitle": p.subtitle, "vendor": idx.vendor_short[i],
            "url": p.url, "picture": p.picture, "price": p.price, "max_price": p.max_price,
            "old_price": p.promo_old if p.promo_pct else 0, "promo_price": p.promo_price if p.promo_pct else 0,
            "available": p.available, "variants": p.n_offers, "type": p.product_type,
            "category": idx.path_names[i][-1] if idx.path_names[i] else "", "badges": badges,
            "score": round(score, 3), "competitor": comp,
        }
        if not short:
            d["path"] = idx.path_names[i]
            d["description"] = p.description
        return d
