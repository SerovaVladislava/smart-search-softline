"""Нормализация текста: токенизация, стемминг, раскладка, транслитерация, фонетический ключ."""
from __future__ import annotations

import re
from functools import lru_cache

import snowballstemmer

_RU = snowballstemmer.stemmer("russian")
_EN = snowballstemmer.stemmer("english")

TOKEN_RE = re.compile(r"[a-zа-я0-9]+(?:[.,][0-9]+)*(?:[+#]+)?", re.IGNORECASE)
CYR_RE = re.compile(r"[а-я]")
LAT_RE = re.compile(r"[a-z]")

# Русские служебные слова и «шумовые» слова запросов интернет-магазина.
STOPWORDS = {
    "и", "в", "во", "на", "с", "со", "для", "по", "под", "к", "ко", "от", "до", "из", "у", "о", "об",
    "а", "но", "или", "не", "что", "как", "это", "the", "a", "an", "of", "for", "and", "to", "in", "on",
    "купить", "цена", "цены", "стоимость", "заказать", "магазин", "недорого", "дешево", "онлайн", "скачать",
    "лицензия", "лицензии", "лицензию", "версия", "версии",
}

_LAYOUT_EN = "qwertyuiop[]asdfghjkl;'zxcvbnm,.`"
_LAYOUT_RU = "йцукенгшщзхъфывапролджэячсмитьбюё"
EN2RU = str.maketrans(_LAYOUT_EN, _LAYOUT_RU)
RU2EN = str.maketrans(_LAYOUT_RU, _LAYOUT_EN)

_TRANSLIT = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "e", "ж": "zh", "з": "z", "и": "i",
    "й": "y", "к": "k", "л": "l", "м": "m", "н": "n", "о": "o", "п": "p", "р": "r", "с": "s", "т": "t",
    "у": "u", "ф": "f", "х": "h", "ц": "ts", "ч": "ch", "ш": "sh", "щ": "sch", "ъ": "", "ы": "y", "ь": "",
    "э": "e", "ю": "yu", "я": "ya",
}


def norm(s: str) -> str:
    return (s or "").lower().replace("ё", "е").replace("​", "")


def tokens(s: str) -> list[str]:
    return TOKEN_RE.findall(norm(s))


@lru_cache(maxsize=500_000)
def stem(tok: str) -> str:
    if tok.isdigit() or len(tok) <= 2:
        return tok
    if CYR_RE.search(tok):
        return _RU.stemWord(tok)
    return _EN.stemWord(tok)


def stems(s: str, drop_stop: bool = True) -> list[str]:
    return [stem(t) for t in tokens(s) if not (drop_stop and t in STOPWORDS)]


def translit(s: str) -> str:
    return "".join(_TRANSLIT.get(ch, ch) for ch in norm(s))


_PHON_RULES = [
    (re.compile(r"kh"), "h"), (re.compile(r"ph"), "f"), (re.compile(r"ck"), "k"), (re.compile(r"x"), "ks"),
    (re.compile(r"w"), "v"), (re.compile(r"q"), "k"), (re.compile(r"c(?=[eiy])"), "s"), (re.compile(r"c"), "k"),
    (re.compile(r"[yj]"), "i"), (re.compile(r"ee"), "i"), (re.compile(r"oo"), "u"), (re.compile(r"(.)\1+"), r"\1"),
]


@lru_cache(maxsize=500_000)
def phon(s: str) -> str:
    """Фонетический латинский ключ: «астра линукс» и «Astra Linux» дают близкие строки."""
    t = translit(s)
    t = re.sub(r"[^a-z0-9 ]+", " ", t)
    for rx, rep in _PHON_RULES:
        t = rx.sub(rep, t)
    return re.sub(r"\s+", " ", t).strip()


def layout_swap(tok: str) -> str | None:
    """Исправление неправильной раскладки: «cthdth» -> «сервер», «фтнвуыл» -> «anydesk»."""
    if LAT_RE.search(tok) and not CYR_RE.search(tok):
        return tok.translate(EN2RU)
    if CYR_RE.search(tok) and not LAT_RE.search(tok):
        return tok.translate(RU2EN)
    return None


def is_cyr(tok: str) -> bool:
    return bool(CYR_RE.search(tok))
