"""Загрузка наборов пар и сокращённая стратифицированная выборка.

Формат прототипа — JSONL, по строке на пару:
  {"id": "...", "code1": "...", "code2": "...", "label": true, "language": "java",
   "dataset": "CN-random", "similarity": 0.43}
Поле similarity необязательно — при отсутствии оно вычисляется.
Наборы авторов (Zenodo 15019503) приводятся к этому формату скриптом
experiments/convert_authors.py (код пар извлекается из batch-файлов авторов).
"""
from __future__ import annotations

import csv
import json
import random
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, List, Optional

from .similarity import lexical_similarity, similarity_bin


@dataclass
class CodePair:
    id: str
    code1: str
    code2: str
    label: Optional[bool]  # None — разметка неизвестна (режим проверки чужих работ)
    language: str = "java"
    dataset: str = ""
    similarity: Optional[float] = None
    clone_type: Optional[str] = None

    def ensure_similarity(self) -> float:
        if self.similarity is None:
            self.similarity = lexical_similarity(self.code1, self.code2, self.language)
        return self.similarity

    @property
    def bin(self) -> str:
        return similarity_bin(self.ensure_similarity())


def _to_bool(v) -> bool:
    if isinstance(v, bool):
        return v
    return str(v).strip().lower() in ("1", "true", "yes", "clone", "t")


def _from_dict(d: dict, i: int, default_dataset: str = "") -> CodePair:
    return CodePair(
        id=str(d.get("id", i)), code1=d["code1"], code2=d["code2"], label=_to_bool(d["label"]) if d.get("label") not in (None, "") else None,
        language=d.get("language", "java"), dataset=d.get("dataset", default_dataset),
        similarity=float(d["similarity"]) if d.get("similarity") not in (None, "") else None,
        clone_type=d.get("clone_type"),
    )


def load_jsonl(path, dataset: str = "") -> List[CodePair]:
    out = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if line.strip():
                out.append(_from_dict(json.loads(line), i, dataset or Path(path).stem))
    return out


def load_csv(path, dataset: str = "") -> List[CodePair]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        header = f.readline()
        f.seek(0)
        # разделитель определяется по строке заголовков (в коде фрагментов «;» встречается часто):
        # «;» — CSV из Excel с русскими настройками, «,» — обычный CSV
        delim = ";" if header.count(";") > header.count(",") else ","
        return [_from_dict(r, i, dataset or Path(path).stem) for i, r in enumerate(csv.DictReader(f, delimiter=delim))]


def load_json(path, dataset: str = "") -> List[CodePair]:
    """JSON-файл: список пар или объект {"pairs": [...]}."""
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    items = data["pairs"] if isinstance(data, dict) else data
    return [_from_dict(d, i, dataset or Path(path).stem) for i, d in enumerate(items)]


def load_pairs(path, dataset: str = "") -> List[CodePair]:
    """Загрузка пар из CSV, JSON или JSONL (формат определяется по расширению файла)."""
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix == ".csv":
        return load_csv(p, dataset)
    if suffix == ".json":
        return load_json(p, dataset)
    return load_jsonl(p, dataset)


def save_jsonl(pairs: Iterable[CodePair], path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(asdict(p), ensure_ascii=False) + "\n")


def stratified_sample(pairs: List[CodePair], per_cell: int, seed: int = 42) -> List[CodePair]:
    """Сокращённая выборка: не более per_cell пар на ячейку (диапазон схожести × метка).
    Сохраняет форму распределения по диапазонам, как при построении наборов в статье."""
    cells = defaultdict(list)
    for p in pairs:
        cells[(p.bin, p.label)].append(p)
    rng = random.Random(seed)
    out = []
    for key in sorted(cells):
        items = cells[key][:]
        rng.shuffle(items)
        out.extend(items[:per_cell])
    return out


def proportional_sample(pairs: List[CodePair], fraction: float, seed: int = 42) -> List[CodePair]:
    """Пропорциональная выборка доли fraction из каждой ячейки (для CN-random/BCB-random)."""
    cells = defaultdict(list)
    for p in pairs:
        cells[(p.bin, p.label)].append(p)
    rng = random.Random(seed)
    out = []
    for key in sorted(cells):
        items = cells[key][:]
        rng.shuffle(items)
        out.extend(items[:max(1, round(len(items) * fraction))])
    return out
