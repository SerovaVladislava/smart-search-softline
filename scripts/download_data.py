"""Докачать большие файлы, если их нет: python scripts/download_data.py

Обычно фид каталога и модель приходят вместе с репозиторием через Git LFS (git lfs pull).
Скрипт нужен как запасной путь: если LFS не установлен, кончилась квота GitHub или файлы
скопированы без них. Уже скачанные файлы не трогает.

* data/feed.xml, data/queries.xlsx, data/task.pdf — с Google Drive заказчика (материалы задачи);
* cache/models/multilingual-e5-small — нейросеть для смыслового поиска с HuggingFace (~470 МБ);
* --rubert — дополнительно rubert-tiny2 (~115 МБ), нужна только для scripts/compare_models.py.
"""
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODELS = ROOT / "cache" / "models"

DRIVE_FILES = {  # папка задачи: https://drive.google.com/drive/folders/1KPh2iP3na1fdNlsYYErohSRvR7GD_Eua
    "feed.xml": "1l0PIJWQ6u7nwymZhp-A2tVTTkg7ugg2E",
    "queries.xlsx": "14mr7BVMGiQK-vWVv6NV8-CS5h2lml_ay",
    "task.pdf": "1ZMVxRKm0c41A2--ihZNS-cTuLIl3Q0Hv",
}
HF_MODELS = {
    "multilingual-e5-small": ("intfloat/multilingual-e5-small",
                              ["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
                               "special_tokens_map.json", "sentencepiece.bpe.model"]),
    "rubert-tiny2": ("cointegrated/rubert-tiny2",
                     ["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
                      "special_tokens_map.json", "vocab.txt"]),
}


def missing(path: Path) -> bool:
    """Файла нет, он пустой или это указатель Git LFS вместо содержимого."""
    if not path.exists() or path.stat().st_size == 0:
        return True
    with open(path, "rb") as f:
        return f.read(40).startswith(b"version https://git-lfs")


def download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {dest.name}: {done / 2**20:.0f} / {total / 2**20:.0f} МБ", end="", flush=True)
            else:
                print(f"\r  {dest.name}: {done / 2**20:.0f} МБ", end="", flush=True)
    print()
    tmp.replace(dest)


def main() -> None:
    for name, file_id in DRIVE_FILES.items():
        dest = DATA / name
        if missing(dest):
            print(f"Скачиваю {name} с Google Drive ...")
            download(f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t", dest)
        else:
            print(f"{name}: уже есть")

    wanted = ["multilingual-e5-small"] + (["rubert-tiny2"] if "--rubert" in sys.argv else [])
    for folder in wanted:
        repo, files = HF_MODELS[folder]
        target = MODELS / folder
        if missing(target / "model.safetensors"):
            print(f"Скачиваю модель {repo} ...")
            from huggingface_hub import snapshot_download
            snapshot_download(repo, local_dir=str(target), allow_patterns=files)
        else:
            print(f"Модель {folder}: уже есть")
    print("Готово.")


if __name__ == "__main__":
    main()
