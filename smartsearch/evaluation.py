"""Оценка качества поиска на эталонной выборке заказчика и на проверках из ТЗ."""
from urllib.parse import urlparse

import openpyxl
from rapidfuzz import fuzz

from .text import phon

# Проверки из ТЗ: (запрос, функция-проверка карточки, описание ожидания)
EXTRA = [
    ("сервер", lambda it, ix: "Серверы и опции" in ix.path_names[it["id"]], "серверное оборудование, а не ПО"),
    ("cthdth", lambda it, ix: "Серверы и опции" in ix.path_names[it["id"]], "раскладка: сервер"),
    ("ПО для сервера", lambda it, ix: it["type"] == "софт", "ПО для установки на сервер"),
    ("антивирь", lambda it, ix: "антивирус" in " ".join(ix.path_names[it["id"]]).lower(), "антивирус"),
    ("антивирь для офиса", lambda it, ix: "антивирус" in " ".join(ix.path_names[it["id"]]).lower(), "антивирус"),
    ("офис", lambda it, ix: "офис" in " ".join(ix.path_names[it["id"]]).lower(), "офисный пакет"),
    ("винда", lambda it, ix: "windows" in it["title"].lower(), "Windows"),
    ("винда 11 про", lambda it, ix: "windows 11" in it["title"].lower(), "Windows 11 Pro"),
    ("астра линукс", lambda it, ix: "astra linux" in it["title"].lower(), "Astra Linux"),
    ("мдаемон", lambda it, ix: "mdaemon" in it["title"].lower(), "MDaemon"),
    ("касперский", lambda it, ix: "kaspersky" in it["title"].lower() or "касперск" in it["vendor"].lower(), "Kaspersky"),
    ("каспер малый офис", lambda it, ix: "small office" in it["title"].lower(), "KSOS"),
    ("крипта про", lambda it, ix: "криптопро" in it["title"].lower(), "КриптоПро"),
    ("эникдеск", lambda it, ix: "anydesk" in it["title"].lower(), "AnyDesk"),
    ("ноут", lambda it, ix: "Ноутбуки" in ix.path_names[it["id"]], "ноутбуки"),
    ("бесперебойник", lambda it, ix: "ибп" in it["title"].lower() or "ИБП" in " ".join(ix.path_names[it["id"]]), "ИБП"),
    ("свитч", lambda it, ix: "Коммутаторы" in ix.path_names[it["id"]], "коммутатор"),
    ("отечественная ос", lambda it, ix: "Российские операционные системы (Импортозамещение)" in ix.path_names[it["id"]], "российская ОС"),
    ("бэкап", lambda it, ix: "резерв" in " ".join(ix.path_names[it["id"]]).lower(), "резервное копирование"),
    ("автокад", lambda it, ix: "autocad" in it["title"].lower(), "AutoCAD или аналог"),
    ("фаервол", lambda it, ix: any(w in (it["title"] + " " + " ".join(ix.path_names[it["id"]])).lower() for w in ("межсетев", "ngfw", "firewall")), "межсетевой экран"),
    ("касперкий смал офис", lambda it, ix: "small office" in it["title"].lower(), "опечатки: KSOS"),
    ("майкрасофт офис 2024", lambda it, ix: "office" in it["title"].lower() and "2024" in it["title"], "опечатка: Office 2024"),
    ("фтнвуыл", lambda it, ix: "anydesk" in it["title"].lower(), "раскладка: anydesk"),
    ("виндовс сервер", lambda it, ix: "windows server" in it["title"].lower(), "Windows Server"),
    ("мфу", lambda it, ix: "мфу" in it["title"].lower(), "МФУ"),
    ("видюха", lambda it, ix: "Видеокарты" in ix.path_names[it["id"]], "видеокарта"),
]


def url_target(url: str):
    u = urlparse(url)
    parts = [p for p in u.path.split("/") if p]
    vendor = parts[0] if parts else ""
    slug = parts[1].replace("-", " ") if len(parts) > 1 else ""
    return vendor, slug


def matches(item, ix, vendor, slug):
    p = ix.products[item["id"]]
    if p.vendor_slug != vendor:
        return False
    if not slug:
        return True
    slug_ru = slug.replace("dlya", "для").replace(" i ", " и ")
    title = phon(p.title)
    return max(fuzz.token_set_ratio(phon(slug), title), fuzz.token_set_ratio(phon(slug_ru), title)) >= 70


def _txt(it, ix):
    return (it["title"] + " " + " ".join(ix.path_names[it["id"]]) + " " + it["vendor"]).lower()


# Описательные запросы без названия товара — здесь нужен смысловой (нейросетевой) поиск
DESCRIPTIVE = [
    ("программа чтобы подключаться к компьютеру сотрудника из дома",
     lambda it, ix: "удален" in _txt(it, ix), "удалённый доступ"),
    ("чем защитить компьютеры в небольшой фирме от вирусов",
     lambda it, ix: "антивирус" in _txt(it, ix) or "security" in _txt(it, ix), "антивирус для бизнеса"),
    ("софт для бухгалтерии", lambda it, ix: "бухгалтер" in _txt(it, ix) or "учет" in _txt(it, ix), "бухгалтерия/учёт"),
    ("чертить детали в 3д", lambda it, ix: any(w in _txt(it, ix) for w in ("сапр", "машиностро", "3d графики", "cad", "компас")),
     "САПР / 3D-моделирование"),
    ("проводить онлайн-встречи с клиентами",
     lambda it, ix: any(w in _txt(it, ix) for w in ("онлайн общения", "связь", "конференц", "вебинар", "webinar", "линк", "jazz", "коммуникации")),
     "видеоконференции"),
    ("хранить резервные копии серверов", lambda it, ix: "резерв" in _txt(it, ix) or "бэкап" in _txt(it, ix), "резервное копирование"),
    ("подписывать документы для налоговой",
     lambda it, ix: any(w in _txt(it, ix) for w in ("криптопро", "подпис", "рутокен", "jacarta", "эцп", "сбис", "контур", "отчетност")),
     "электронная подпись / отчётность"),
    ("замена фотошопу", lambda it, ix: any(w in _txt(it, ix) for w in ("графические редакторы", "обработки цифрового фото", "photo")),
     "графический редактор"),
]



def _has(*words):
    return lambda it, ix: any(w in _txt(it, ix) for w in words)


# Набор для доработки: на этих запросах подбирались описания назначения разделов (CATEGORY_HINTS)
DESCRIPTIVE_MORE = [
    ("программа для учета рабочего времени сотрудников", _has("контроля персонала", "time", "учет рабоч", "учета времени"), "учёт рабочего времени"),
    ("сделать сайт для компании", _has("создания сайтов", "веб-дизайна", "html", "cms", "битрикс"), "конструктор сайтов"),
    ("распознать текст со скана", _has("распознавания", "finereader", "ocr", "readiris"), "OCR"),
    ("монтировать видео для ютуба", _has("видеоредактор", "video"), "видеоредактор"),
    ("перевести документ на английский", _has("переводчик", "словар", "lingvo", "translat", "promt"), "переводчик"),
    ("найти уязвимости в сети", _has("уязвим", "сканер", "maxpatrol", "redcheck", "защищенност"), "сканер уязвимостей"),
    ("нарисовать схему бизнес-процесса", _has("схемы и диаграммы", "visio", "диаграм", "bpm", "процесс"), "диаграммы / BPM"),
    ("вести клиентов и сделки", _has("crm"), "CRM"),
    ("защитить сайт сертификатом https", _has("ssl"), "SSL-сертификат"),
    ("сжать файлы в архив", _has("архиватор", "winrar", "7-zip", "zip"), "архиватор"),
    ("проверять сотрудников чтобы не сливали данные", _has("dlp", "контроля персонала", "утечк", "стахановец", "infowatch", "searchinform"), "DLP / контроль"),
    ("запустить несколько операционных систем на одном компьютере", _has("виртуализ", "vmware", "virtualbox", "hyper-v"), "виртуализация"),
]

# Контрольный набор: записан до доработки, подсказки под него не подбирались.
# Первые 11 — те же темы другими словами (проверка, что доработка обобщается),
# последние 7 — темы, для которых подсказок нет вовсе (проверка базовой модели).
DESCRIPTIVE_HOLDOUT = [
    ("смонтировать ролик из отпуска", _has("видеоредактор", "video"), "видеоредактор"),
    ("автоматический перевод текста с английского", _has("переводчик", "promt", "translat", "lingvo", "словар"), "переводчик"),
    ("оцифровать бумажные документы", _has("распознав", "finereader", "ocr", "readiris", "contentreader"), "OCR"),
    ("проверить сеть компании на дыры в защите", _has("уязвим", "сканер-вс", "maxpatrol", "redcheck", "защищенност"), "сканер уязвимостей"),
    ("следить за активностью сотрудников за компьютером", _has("контроля персонала", "стахановец", "dlp", "мониторинг сотруд", "time"), "контроль сотрудников"),
    ("https для интернет-магазина", _has("ssl"), "SSL-сертификат"),
    ("виртуальная машина для тестирования", _has("виртуализ", "vmware", "virtualbox", "hyper-v"), "виртуализация"),
    ("открыть rar и zip", _has("архиватор", "winrar", "7-zip"), "архиватор"),
    ("база клиентов для отдела продаж", _has("crm"), "CRM"),
    ("создать интернет-магазин", _has("создания сайтов", "cms", "битрикс", "интернет-магазин"), "сайт / магазин"),
    ("нарисовать блок-схему алгоритма", _has("схемы и диаграммы", "visio", "диаграм", "flowchart"), "диаграммы"),
    ("записать звук для подкаста", _has("аудиоредактор", "audio", "звук"), "аудиоредактор"),
    ("конвертировать видео в mp4", _has("конвертер", "convert", "кодировщик"), "видеоконвертер"),
    ("восстановить удаленные файлы с флешки", _has("восстановлен", "recovery"), "восстановление данных"),
    ("нарисовать план квартиры", _has("архитектор", "интерьер", "планировк", "дизайн", "сапр"), "планировка / дизайн"),
    ("составить смету на ремонт", _has("смет", "строитель"), "сметы"),
    ("очистить компьютер от мусора и ускорить", _has("очистки диска", "настройки системы", "оптимиз", "clean"), "очистка / оптимизация"),
    ("карта с пробками для логистики", _has("карты и сервисы", "навигац", "гис", "gis", "логист", "яндекс карт"), "карты / логистика"),
]

def _check_group(eng, group):
    ix = eng.idx
    out = []
    for q, check, desc in group:
        res = eng.search(q)
        items = res["items"]
        good = [bool(check(it, ix)) for it in items[:4]]
        u = res["understood"]
        notes = [f"{c['from']} → {c['to']}" for c in u["corrections"]] + [f"{s['from']} ≈ {s['to']}" for s in u["synonyms"]]
        if u.get("semantic"):
            notes.append("по смыслу")
        out.append({"query": q, "expect": desc, "top": items[0]["title"], "ok": bool(good and good[0]),
                    "good4": sum(good), "notes": notes, "ms": res["ms"]})
    return out


def run_eval(eng, queries_path) -> dict:
    ix = eng.idx
    wb = openpyxl.load_workbook(queries_path, read_only=True)
    rows = [r for ws in wb.worksheets for r in ws.iter_rows(values_only=True)][1:]
    gold = []
    for q, url in rows:
        q = str(q)
        vendor, slug = url_target(url)
        res = eng.search(q)
        items = res["items"]
        rank = next((k + 1 for k, it in enumerate(items[:10]) if matches(it, ix, vendor, slug)), None)
        gold.append({"query": q, "target": url, "top": items[0]["title"], "rank": rank, "n": len(items), "ms": res["ms"]})
    extra = _check_group(eng, EXTRA)
    descriptive = _check_group(eng, DESCRIPTIVE)
    more = _check_group(eng, DESCRIPTIVE_MORE)
    holdout = _check_group(eng, DESCRIPTIVE_HOLDOUT)
    n = len(gold) or 1
    return {
        "gold": gold, "extra": extra, "descriptive": descriptive, "descriptive_more": more, "holdout": holdout,
        "more_ok": sum(e["ok"] for e in more) / (len(more) or 1),
        "holdout_ok": sum(e["ok"] for e in holdout) / (len(holdout) or 1),
        "descriptive_ok": sum(e["ok"] for e in descriptive) / (len(descriptive) or 1),
        "semantic": eng.semantic is not None,
        "hit1": sum(g["rank"] == 1 for g in gold) / n, "hit4": sum(bool(g["rank"] and g["rank"] <= 4) for g in gold) / n,
        "mrr": sum(1 / g["rank"] for g in gold if g["rank"]) / n, "min4": sum(g["n"] >= 4 for g in gold) / n,
        "extra_ok": sum(e["ok"] for e in extra) / (len(extra) or 1),
    }
