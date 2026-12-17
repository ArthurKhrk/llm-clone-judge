"""Метрики качества и согласованности."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


@dataclass
class Scores:
    tp: int
    fp: int
    tn: int
    fn: int
    unknown: int

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0

    def as_row(self) -> Dict[str, float]:
        return {"tp": self.tp, "fp": self.fp, "tn": self.tn, "fn": self.fn, "unknown": self.unknown,
                "precision": round(self.precision, 3), "recall": round(self.recall, 3), "f1": round(self.f1, 3)}


def confusion(y_true: Sequence[bool], y_pred: Sequence[Optional[bool]], unknown_as: Optional[bool] = None) -> Scores:
    """Нераспознанные ответы (None) по умолчанию исключаются из подсчёта, как у авторов статьи
    (это подтверждено пересчётом их табл. 3). unknown_as=False — считать их ответом «нет».
    Число нераспознанных сохраняется в поле unknown в любом случае."""
    tp = fp = tn = fn = unk = 0
    for t, p in zip(y_true, y_pred):
        if p is None:
            unk += 1
            p = unknown_as
            if p is None:
                continue
        if t and p:
            tp += 1
        elif t and not p:
            fn += 1
        elif not t and p:
            fp += 1
        else:
            tn += 1
    return Scores(tp, fp, tn, fn, unk)


def scores_by_bin(y_true, y_pred, bins: Sequence[str]) -> Dict[str, Scores]:
    groups: Dict[str, Tuple[List, List]] = defaultdict(lambda: ([], []))
    for t, p, b in zip(y_true, y_pred, bins):
        groups[b][0].append(t)
        groups[b][1].append(p)
    return {b: confusion(t, p) for b, (t, p) in sorted(groups.items())}


def consistency_at_k(runs: List[List[Optional[bool]]], k: int) -> float:
    """Доля пар, для которых первые k ответов совпадают (runs[i] — ответы i-й пары)."""
    eligible = [r[:k] for r in runs if len(r) >= k]
    if not eligible:
        return 0.0
    return sum(1 for r in eligible if len(set(r)) == 1) / len(eligible)


def consistency_curve(runs: List[List[Optional[bool]]], max_k: int = 5) -> Dict[int, float]:
    return {k: round(consistency_at_k(runs, k), 3) for k in range(2, max_k + 1)}


def f1_range_over_repeats(y_true: Sequence[bool], runs: List[List[Optional[bool]]]) -> Tuple[float, List[float]]:
    """F1 по каждой j-й попытке и их размах (max - min), как в табл. 7 статьи."""
    n = min(len(r) for r in runs)
    f1s = [confusion(y_true, [r[j] for r in runs]).f1 for j in range(n)]
    return (max(f1s) - min(f1s) if f1s else 0.0), f1s
