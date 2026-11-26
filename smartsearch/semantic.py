"""Нейросетевой смысловой поиск: эмбеддинги текста (локально, без внешних API).

Поддерживаются две модели (см. MODELS): multilingual-e5-small (по умолчанию) и rubert-tiny2.

Каждая карточка товара кодируется в вектор 384 чисел по тексту «название + категория + вендор + описание».
Запрос кодируется той же моделью; косинусная близость показывает смысловое сходство, даже когда
в запросе и в карточке нет общих слов («подключаться к компьютеру сотрудника из дома» -> AnyDesk).
"""
from __future__ import annotations

import hashlib
import json
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np

MODEL_NAME = "intfloat/multilingual-e5-small"

# Настройки моделей: папка в cache/models, способ свёртки векторов токенов и префиксы запрос/документ
MODELS = {
    "e5": {"dir": "multilingual-e5-small", "hf": "intfloat/multilingual-e5-small", "pool": "mean",
           "query": "query: ", "passage": "passage: ", "cache": "emb_e5"},
    "rubert-tiny2": {"dir": "rubert-tiny2", "hf": "cointegrated/rubert-tiny2", "pool": "cls",
                     "query": "", "passage": "", "cache": "emb_rubert-tiny2"},
}


def _enrichment(idx, i: int) -> list[str]:
    """Назначение раздела и сведения вендора из базы знаний — смысл, которого нет в названии товара."""
    from .knowledge import CATEGORY_HINTS, VENDORS
    p = idx.products[i]
    path = " / ".join(idx.path_names[i]).lower()
    out = [hint for keys, hint in CATEGORY_HINTS if any(k in path for k in keys)][:2]
    hay = (p.vendor + " " + p.vendor_slug).lower()
    for v in VENDORS:
        if any(m in hay for m in v["match"]):
            out.append(v["about"].split(". ")[0])
            break
    return out


def product_text(idx, i: int, enrich: bool = True, prefix: str = "passage: ") -> str:
    p = idx.products[i]
    parts = [p.title]
    if p.subtitle:
        parts.append(p.subtitle)
    parts.append("Категория: " + " › ".join(idx.path_names[i][-2:]))
    if enrich:
        parts.extend(_enrichment(idx, i))
    parts.append("Производитель: " + idx.vendor_short[i])
    if p.description:
        parts.append(p.description[:160])
    return prefix + ". ".join(parts)


def _h(t: str) -> str:
    return hashlib.md5(t.encode("utf-8")).hexdigest()[:12]


class SemanticIndex:
    def __init__(self, model_dir: str | Path, cache_dir: str | Path, threads: int = 4, kind: str = "e5"):
        import torch
        from transformers import AutoModel, AutoTokenizer

        torch.set_num_threads(threads)
        self.torch = torch
        self.kind = kind
        self.cfg = MODELS[kind]
        self.name = self.cfg["hf"]
        self.model_dir = Path(model_dir)
        self.cache_dir = Path(cache_dir)
        self.tok = AutoTokenizer.from_pretrained(self.model_dir)
        self.model = AutoModel.from_pretrained(self.model_dir).eval()
        self.emb: np.ndarray | None = None
        self._qcache: OrderedDict[str, np.ndarray] = OrderedDict()

    def _encode(self, texts: list[str], max_len: int) -> np.ndarray:
        torch = self.torch
        with torch.inference_mode():
            b = self.tok(texts, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
            out = self.model(**b).last_hidden_state
            if self.cfg["pool"] == "cls":
                vec = out[:, 0, :]
            else:
                mask = b["attention_mask"].unsqueeze(-1).to(out.dtype)
                vec = (out * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
            vec = torch.nn.functional.normalize(vec, p=2, dim=1)
        return vec.cpu().numpy().astype(np.float32)

    def build(self, idx, batch: int = 64, log=print) -> None:
        """Векторы карточек с кэшем: пересчитываются только карточки, чей текст изменился."""
        pref = self.cfg["passage"]
        texts = [product_text(idx, i, prefix=pref) for i in range(len(idx.products))]
        hashes = [_h(t) for t in texts]
        c = self.cfg["cache"]
        f_emb = self.cache_dir / f"{c}.npy"
        f_meta = self.cache_dir / f"{c}.json"
        f_hash = self.cache_dir / f"{c}_hashes.json"
        emb, old = None, None
        if f_emb.exists():
            emb = np.load(f_emb)
            if f_hash.exists():
                old = json.loads(f_hash.read_text())
            elif f_meta.exists():  # кэш первой версии: векторы посчитаны по тексту без обогащения
                plain = [product_text(idx, i, enrich=False, prefix=pref) for i in range(len(idx.products))]
                key = hashlib.md5("\n".join(plain).encode("utf-8")).hexdigest()[:16]
                if json.loads(f_meta.read_text()).get("key") == key:
                    old = [_h(t) for t in plain]
        if emb is None or old is None or len(old) != len(texts) or emb.shape[0] != len(texts):
            emb = np.zeros((len(texts), self.model.config.hidden_size), dtype=np.float32)
            todo = list(range(len(texts)))
        else:
            todo = [i for i, (x, y) in enumerate(zip(old, hashes)) if x != y]
        if todo:
            log(f"Считаю эмбеддинги {len(todo):,} из {len(texts):,} карточек моделью {self.name} ...")
            t0 = time.time()
            todo.sort(key=lambda i: len(texts[i]))  # похожие длины в одном батче — меньше паддинга
            for k in range(0, len(todo), batch):
                ids = todo[k:k + batch]
                emb[ids] = self._encode([texts[i] for i in ids], max_len=160)
                if k // batch % 40 == 0:
                    log(f"  {k + len(ids):,}/{len(todo):,}  ({time.time() - t0:.0f} c)")
            np.save(f_emb, emb)
            f_hash.write_text(json.dumps(hashes))
            f_meta.write_text(json.dumps({"model": self.name, "n": len(texts), "updated": len(todo),
                                          "seconds": round(time.time() - t0)}))
            log(f"  готово за {time.time() - t0:.0f} c")
        self.emb = emb

    def query(self, text: str) -> np.ndarray:
        text = text.strip().lower()
        v = self._qcache.get(text)
        if v is None:
            v = self._encode([self.cfg["query"] + text], max_len=64)[0]
            self._qcache[text] = v
            if len(self._qcache) > 2000:
                self._qcache.popitem(last=False)
        else:
            self._qcache.move_to_end(text)
        return v

    def sims(self, text: str) -> np.ndarray:
        return self.emb @ self.query(text)
