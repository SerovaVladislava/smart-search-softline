"""Парсинг YML-фида store.softline.ru и сборка карточек товаров (группировка SKU по group_id)."""
from __future__ import annotations

import html
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from lxml import etree

JUNK_PARAM_VALUES = {"другое или отсутствует", "не определено", "нет", ""}
SKIP_PARAMS = {"Тип поставки", "Способ доставки", "Компоненты пакетов"}


@dataclass(slots=True)
class Offer:
    id: str
    name: str
    vendor: str
    vendor_slug: str
    url: str
    price: float
    oldprice: float
    category_id: str
    picture: str
    available: bool
    description: str
    group_id: str
    params: tuple


@dataclass(slots=True)
class Category:
    id: str
    name: str
    parent: str | None
    children: list = field(default_factory=list)


@dataclass(slots=True)
class Product:
    pid: int
    group_id: str
    title: str
    vendor: str
    vendor_slug: str
    category_id: str
    url: str
    picture: str
    price: float          # минимальная цена среди доступных SKU (0 — по запросу)
    oldprice: float       # «зачёркнутая» цена для той же SKU
    available: bool
    n_offers: int
    product_type: str     # софт / электроника / ...
    registry: bool        # в реестре отечественного ПО
    description: str
    variants: str         # уникальные слова из названий всех SKU
    params: dict
    offer_ids: list
    subtitle: str = ""    # уточнение из названия SKU (редакция, срок, тариф)
    promo_pct: int = 0    # максимальная скидка среди доступных SKU группы
    promo_price: float = 0.0
    promo_old: float = 0.0
    promo_url: str = ""
    max_price: float = 0.0

    @property
    def discount(self) -> int:
        return self.promo_pct


def _f(x: str | None) -> float:
    try:
        return float(x or 0)
    except ValueError:
        return 0.0


def _slug(url: str) -> str:
    m = re.match(r"https?://[^/]+/([^/?#]+)", url or "")
    return m.group(1) if m else ""


def parse_feed(path: str):
    cats: dict[str, Category] = {}
    offers: list[Offer] = []
    for _, el in etree.iterparse(path, events=("end",), tag=("offer", "category"), huge_tree=True,
                                 load_dtd=False, no_network=True, resolve_entities=False):
        if el.tag == "category":
            cats[el.get("id")] = Category(el.get("id"), (el.text or "").strip().replace("​", ""), el.get("parentId"))
            el.clear()
            continue
        d = {}
        params = []
        for ch in el:
            if ch.tag == "param":
                nm, val = ch.get("name") or "", (ch.text or "").strip()
                if nm not in SKIP_PARAMS and val.lower() not in JUNK_PARAM_VALUES:
                    params.append((nm, val))
            else:
                d[ch.tag] = (ch.text or "").strip()
        offers.append(Offer(
            id=el.get("id"), name=html.unescape(html.unescape(d.get("name", ""))),
            vendor=html.unescape(html.unescape(d.get("vendor", ""))),
            vendor_slug=_slug(d.get("vendorUrl", "")), url=d.get("url", ""), price=_f(d.get("price")),
            oldprice=_f(d.get("oldprice")), category_id=d.get("categoryId", ""), picture=d.get("picture", ""),
            available=el.get("available") == "true", description=html.unescape(d.get("description", "")),
            group_id=d.get("group_id") or el.get("group_id") or ("o" + el.get("id")), params=tuple(params),
        ))
        el.clear()
        while el.getprevious() is not None:
            del el.getparent()[0]
    for c in cats.values():
        if c.parent and c.parent in cats:
            cats[c.parent].children.append(c.id)
    return cats, offers


_CUT_RE = re.compile(r"\s*[\(,\[]")


def _base_name(name: str) -> str:
    m = _CUT_RE.search(name)
    return (name[: m.start()] if m and m.start() > 3 else name).strip()


def _common_prefix_words(names: list[str]) -> str:
    split = [n.split() for n in names]
    out = []
    for words in zip(*split):
        if all(w == words[0] for w in words):
            out.append(words[0])
        else:
            break
    return " ".join(out).rstrip(",;:-–")


def _strip_vendor(title: str, vendor: str) -> str:
    """«Adobe Systems Adobe InCopy CC» -> «Adobe InCopy CC», но «Киберпротект Кибер Бэкап» не трогаем."""
    v = vendor.strip()
    if v and title.startswith(v + " "):
        rest = title[len(v) + 1:]
        first = v.split()[0].lower()
        if rest.lower().startswith(first) or len(v.split()) > 1:
            return rest
    return title


def build_products(cats: dict[str, Category], offers: list[Offer]) -> list[Product]:
    groups: dict[str, list[Offer]] = defaultdict(list)
    for o in offers:
        groups[o.group_id].append(o)
    products: list[Product] = []
    for gid, offs in groups.items():
        names = [o.name for o in offs]
        base_names = Counter(_base_name(n) for n in names)
        title = base_names.most_common(1)[0][0]
        if len(base_names) > 1:
            cp = _common_prefix_words([_base_name(n) for n in names])
            if len(cp.split()) >= 2:
                title = cp
        if gid in cats and len(cats[gid].name) > 2 and len(offs) > 1:
            cat_title = cats[gid].name
            if len(cat_title) >= len(title) * 0.5:
                title = cat_title
        vendor = Counter(o.vendor for o in offs).most_common(1)[0][0]
        title = _strip_vendor(title, vendor)
        priced = [o for o in offs if o.available and o.price > 0] or [o for o in offs if o.price > 0] or offs
        best = min(priced, key=lambda o: o.price if o.price > 0 else 1e18)
        params: dict[str, Counter] = defaultdict(Counter)
        for o in offs:
            for k, v in o.params:
                params[k][v] += 1
        ptype = params.get("Тип продукта", Counter({"": 1})).most_common(1)[0][0]
        registry = any(re.search(r"\d", v) for v in params.get("Номер записи в реестре отечественного ПО", {}))
        words, seen = [], set()
        for n in names:
            for w in n.split():
                lw = w.lower()
                if lw not in seen:
                    seen.add(lw)
                    words.append(w)
        desc = Counter(o.description for o in offs if o.description).most_common(1)
        promo = max((o for o in offs if o.available and o.oldprice > o.price > 0),
                    key=lambda o: (o.oldprice - o.price) / o.oldprice, default=None)
        subtitle = ""
        if len(offs) == 1:
            rest = best.name
            for prefix in (vendor + " ", title):
                if rest.startswith(prefix):
                    rest = rest[len(prefix):]
            subtitle = rest.strip(" ,:;-–").strip()
            if subtitle.startswith("(") and subtitle.count("(") == 1 and subtitle.endswith(")"):
                subtitle = subtitle[1:-1]
        prices = [o.price for o in offs if o.price > 0]
        products.append(Product(
            pid=len(products), group_id=gid, title=title, vendor=vendor, vendor_slug=offs[0].vendor_slug,
            category_id=Counter(o.category_id for o in offs).most_common(1)[0][0], url=best.url,
            picture=best.picture, price=best.price, oldprice=best.oldprice if best.oldprice > best.price else 0.0,
            available=any(o.available for o in offs), n_offers=len(offs), product_type=ptype, registry=registry,
            description=desc[0][0] if desc else "", variants=" ".join(words)[:2000],
            params={k: [v for v, _ in c.most_common(6)] for k, c in params.items()},
            offer_ids=[o.id for o in offs], subtitle=subtitle[:140],
            promo_pct=int(round(100 * (promo.oldprice - promo.price) / promo.oldprice)) if promo else 0,
            promo_price=promo.price if promo else 0.0, promo_old=promo.oldprice if promo else 0.0,
            promo_url=promo.url if promo else "", max_price=max(prices) if prices else 0.0,
        ))
    return products


def category_path(cats: dict[str, Category], cid: str) -> list[str]:
    path, seen = [], set()
    while cid and cid in cats and cid not in seen:
        seen.add(cid)
        path.append(cid)
        cid = cats[cid].parent
    return list(reversed(path))
