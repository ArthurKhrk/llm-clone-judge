"""Загрузка наборов пар и сокращённая стратифицированная выборка.

Формат прототипа — JSONL, по строке на пару:
  {"id": "...", "code1": "...", "code2": "...", "label": true, "language": "java",
   "dataset": "CN-random", "similarity": 0.43}
Поле similarity необязательно — при отсутствии оно вычисляется.
Наборы авторов (Zenodo 15019503) приводятся к этому формату скриптом
experiments/convert_authors.py (код пар извлекается из batch-файлов авторов).
"""
# ^ Строка документации модуля. Здесь: как читать пары кода из файлов (CSV, JSON, JSONL),
#   как их сохранять и как сделать уменьшенную выборку, чтобы не гонять модель на тысячах пар.

# Разрешает писать подсказки типов вроде List[CodePair] без ошибок в старых версиях Python 3.
from __future__ import annotations

# Модуль csv — чтение таблиц CSV (например, сохранённых из Excel).
import csv
# Модуль json — чтение и запись файлов JSON/JSONL.
import json
# Модуль random — случайное перемешивание пар при составлении выборки.
import random
# defaultdict — словарь, сам создающий пустой список для нового ключа (удобно раскладывать по «ячейкам»).
from collections import defaultdict
# dataclass — короткое описание класса с полями; asdict — превращает такой объект в обычный словарь.
from dataclasses import asdict, dataclass
# Path — удобная работа с путями: расширение файла, имя без расширения, чтение текста.
from pathlib import Path
# Подсказки типов: «перебираемое», «список», «или None». На работу не влияют.
from typing import Iterable, List, Optional

# Из соседнего файла similarity.py: подсчёт лексической схожести и определение её диапазона.
from .similarity import lexical_similarity, similarity_bin


# @dataclass сам создаёт конструктор CodePair(id, code1, code2, label, ...).
@dataclass
# Одна пара фрагментов кода — основная «единица данных» проекта.
class CodePair:
    # Идентификатор пары (строка), чтобы потом находить её в результатах.
    id: str
    # Первый фрагмент кода (текст).
    code1: str
    # Второй фрагмент кода (текст).
    code2: str
    label: Optional[bool]  # None — разметка неизвестна (режим проверки чужих работ)
    # ^ Правильный ответ: True — клон, False — не клон.
    # Язык программирования фрагментов (по умолчанию Java, как в статье).
    language: str = "java"
    # Название набора данных, из которого пара (например «CN-random»).
    dataset: str = ""
    # Лексическая схожесть 0..1; None — ещё не посчитана.
    similarity: Optional[float] = None
    # Тип клона («Type-1» … «Type-4»), если он известен из разметки.
    clone_type: Optional[str] = None

    # Вернуть схожесть пары, посчитав её только при первом обращении («ленивое» вычисление).
    def ensure_similarity(self) -> float:
        # Если схожесть ещё не известна —
        if self.similarity is None:
            # — считаем её по токенам двух фрагментов и запоминаем в объекте.
            self.similarity = lexical_similarity(self.code1, self.code2, self.language)
        # Возвращаем (уже посчитанное или только что вычисленное) значение.
        return self.similarity

    # @property — обращаемся как к полю: pair.bin (без скобок).
    @property
    # Диапазон схожести пары в виде строки, например «[0.4,0.5)» или «[1.0]».
    def bin(self) -> str:
        # Берём схожесть (при необходимости считаем) и превращаем её в подпись диапазона.
        return similarity_bin(self.ensure_similarity())


# Превратить значение метки из файла в True/False (в файлах бывает "1", "yes", "true", "clone" …).
def _to_bool(v) -> bool:
    # Если это уже True или False —
    if isinstance(v, bool):
        # — возвращаем как есть.
        return v
    # Иначе приводим к строке без пробелов маленькими буквами и проверяем по списку «да»-значений.
    # Всё, чего нет в списке (например "0", "no", "false"), считается False.
    return str(v).strip().lower() in ("1", "true", "yes", "clone", "t")


# Собрать CodePair из словаря (одной записи файла). i — номер записи, default_dataset — имя набора по умолчанию.
def _from_dict(d: dict, i: int, default_dataset: str = "") -> CodePair:
    # Создаём и сразу возвращаем пару; поля перечислены по именам.
    return CodePair(
        # id: берём из записи, а если его нет — номер записи; code1/code2 — обязательны (иначе ошибка KeyError);
        # label: если метка есть и не пустая — переводим в True/False, иначе None («неизвестно»).
        id=str(d.get("id", i)), code1=d["code1"], code2=d["code2"], label=_to_bool(d["label"]) if d.get("label") not in (None, "") else None,
        # Язык (по умолчанию java) и имя набора (по умолчанию — переданное в функцию).
        language=d.get("language", "java"), dataset=d.get("dataset", default_dataset),
        # Схожесть: если указана в файле — превращаем в число, иначе None (посчитается позже).
        similarity=float(d["similarity"]) if d.get("similarity") not in (None, "") else None,
        # Тип клона — если есть в записи, иначе None.
        clone_type=d.get("clone_type"),
    )  # конец вызова CodePair(...)


# Прочитать файл JSONL: в каждой строке — отдельный JSON-объект с одной парой.
def load_jsonl(path, dataset: str = "") -> List[CodePair]:
    # Сюда будем складывать прочитанные пары.
    out = []
    # Открываем файл в кодировке UTF-8; with сам закроет файл в конце.
    with open(path, encoding="utf-8") as f:
        # Перебираем строки файла вместе с их номерами (i начинается с 0).
        for i, line in enumerate(f):
            # Пустые строки пропускаем.
            if line.strip():
                # Разбираем JSON строки и превращаем в CodePair; имя набора — переданное или имя файла без расширения.
                out.append(_from_dict(json.loads(line), i, dataset or Path(path).stem))
    # Возвращаем список пар.
    return out


# Прочитать таблицу CSV, где каждая строка — пара (столбцы id, code1, code2, label, ...).
def load_csv(path, dataset: str = "") -> List[CodePair]:
    # "utf-8-sig" — убирает невидимую метку BOM, которую добавляет Excel; newline="" — требование модуля csv.
    with open(path, encoding="utf-8-sig", newline="") as f:
        # Читаем первую строку (заголовки столбцов), чтобы угадать разделитель.
        header = f.readline()
        # Возвращаемся в начало файла, чтобы потом прочитать его целиком.
        f.seek(0)
        # разделитель определяется по строке заголовков (в коде фрагментов «;» встречается часто):
        # «;» — CSV из Excel с русскими настройками, «,» — обычный CSV
        # Если в заголовке точек с запятой больше, чем запятых, — разделитель «;», иначе «,».
        delim = ";" if header.count(";") > header.count(",") else ","
        # DictReader выдаёт каждую строку как словарь {имя столбца: значение}; каждую превращаем в CodePair.
        return [_from_dict(r, i, dataset or Path(path).stem) for i, r in enumerate(csv.DictReader(f, delimiter=delim))]


# Прочитать обычный JSON-файл.
def load_json(path, dataset: str = "") -> List[CodePair]:
    """JSON-файл: список пар или объект {"pairs": [...]}."""
    # Читаем весь файл как текст (без BOM) и разбираем JSON.
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    # Если в файле объект (словарь) — пары лежат в его поле "pairs"; если список — это и есть пары.
    items = data["pairs"] if isinstance(data, dict) else data
    # Каждую запись превращаем в CodePair.
    return [_from_dict(d, i, dataset or Path(path).stem) for i, d in enumerate(items)]


# Универсальная загрузка: сама выбирает, какой из трёх загрузчиков вызвать.
def load_pairs(path, dataset: str = "") -> List[CodePair]:
    """Загрузка пар из CSV, JSON или JSONL (формат определяется по расширению файла)."""
    # Превращаем путь (строку) в объект Path.
    p = Path(path)
    # Берём расширение файла маленькими буквами: ".csv", ".json", ".jsonl" …
    suffix = p.suffix.lower()
    # Таблица CSV —
    if suffix == ".csv":
        # — читаем загрузчиком CSV.
        return load_csv(p, dataset)
    # Обычный JSON —
    if suffix == ".json":
        # — читаем загрузчиком JSON.
        return load_json(p, dataset)
    # Всё остальное (в том числе ".jsonl") читаем как JSONL.
    return load_jsonl(p, dataset)


# Сохранить пары в файл JSONL (по одной паре на строку).
# В самом проекте эта функция сейчас нигде не вызывается — оставлена как вспомогательная.
def save_jsonl(pairs: Iterable[CodePair], path) -> None:
    # Открываем файл на запись ("w" — перезаписать) в UTF-8.
    with open(path, "w", encoding="utf-8") as f:
        # Для каждой пары —
        for p in pairs:
            # — превращаем её в словарь, затем в строку JSON (ensure_ascii=False — русские буквы как есть) и пишем с переводом строки.
            f.write(json.dumps(asdict(p), ensure_ascii=False) + "\n")


# Стратифицированная выборка: из каждой «ячейки» берём не больше per_cell пар. seed — «зерно» случайности.
def stratified_sample(pairs: List[CodePair], per_cell: int, seed: int = 42) -> List[CodePair]:
    """Сокращённая выборка: не более per_cell пар на ячейку (диапазон схожести × метка).
    Сохраняет форму распределения по диапазонам, как при построении наборов в статье."""
    # Словарь ячеек: ключ (диапазон, метка) -> список пар.
    cells = defaultdict(list)
    # Раскладываем все пары по ячейкам.
    for p in pairs:
        # Ключ ячейки — пара «диапазон схожести + клон/не клон».
        cells[(p.bin, p.label)].append(p)
    # Свой генератор случайных чисел с фиксированным seed: при одном и том же seed выборка всегда одинакова (воспроизводимость).
    rng = random.Random(seed)
    # Сюда соберём итоговую выборку.
    out = []
    # Обходим ячейки в отсортированном порядке (тоже ради воспроизводимости).
    # Ограничение: если в одном диапазоне есть пары с label=None и с label=True/False,
    # сортировка упадёт (None нельзя сравнить с True/False) — поэтому нужны размеченные пары.
    for key in sorted(cells):
        # Делаем копию списка ячейки ([:]), чтобы не испортить исходный.
        items = cells[key][:]
        # Перемешиваем копию случайным образом.
        rng.shuffle(items)
        # Берём первые per_cell пар (если пар меньше — берутся все).
        out.extend(items[:per_cell])
    # Возвращаем выборку.
    return out


# Пропорциональная выборка: из каждой ячейки берём одну и ту же долю fraction (например 0.1 = 10 %).
# В самом проекте эта функция сейчас нигде не вызывается.
def proportional_sample(pairs: List[CodePair], fraction: float, seed: int = 42) -> List[CodePair]:
    """Пропорциональная выборка доли fraction из каждой ячейки (для CN-random/BCB-random)."""
    # Словарь ячеек: ключ (диапазон, метка) -> список пар.
    cells = defaultdict(list)
    # Раскладываем все пары по ячейкам.
    for p in pairs:
        # Ключ — диапазон схожести и метка.
        cells[(p.bin, p.label)].append(p)
    # Генератор случайных чисел с фиксированным seed (повторяемый результат).
    rng = random.Random(seed)
    # Итоговая выборка.
    out = []
    # Обходим ячейки по порядку.
    for key in sorted(cells):
        # Копия списка ячейки.
        items = cells[key][:]
        # Перемешиваем.
        rng.shuffle(items)
        # Берём долю fraction от размера ячейки (с округлением), но не меньше одной пары.
        out.extend(items[:max(1, round(len(items) * fraction))])
    # Возвращаем выборку.
    return out
