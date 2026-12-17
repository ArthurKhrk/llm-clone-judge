"""Двухэтапная схема «традиционный детектор -> LLM-судья для неоднозначных пар».

Авторы статьи отмечают высокую стоимость вызовов LLM и предлагают сокращать
число пар, передаваемых модели, с помощью существующих детекторов клонов.
Здесь в роли традиционного детектора — лексическая схожесть по нормализованным
токенам (как детекторы класса SourcererCC/NiCad): пары с sim >= high считаются
клонами, пары с sim < low — неклонами, остальные передаются LLM-судье.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence

from .judge import LLMJudge, Verdict
from .metrics import confusion
from .similarity import lexical_similarity


@dataclass
class Route:
    decision: Optional[bool]  # None -> требуется LLM
    stage: str  # 'lexical-clone', 'lexical-nonclone', 'llm'


def route(sim: float, low: float, high: float) -> Route:
    if sim >= high:
        return Route(True, "lexical-clone")
    if sim < low:
        return Route(False, "lexical-nonclone")
    return Route(None, "llm")


class TwoStageDetector:
    def __init__(self, judge: LLMJudge, low: float = 0.2, high: float = 0.9):
        if not 0.0 <= low <= high <= 1.0 + 1e-9:
            raise ValueError("Нужно 0 <= low <= high <= 1")
        self.judge = judge
        self.low, self.high = low, high
        self.llm_calls = 0

    def detect(self, code1: str, code2: str, language: str = "java") -> Verdict:
        sim = lexical_similarity(code1, code2, language, self.judge.normalize_literals)
        r = route(sim, self.low, self.high)
        if r.decision is not None:
            return Verdict(
                is_clone=r.decision, lexical_similarity=sim, llm_similarity=None, clone_type=None,
                votes=[], agreement=1.0,
                rationale=f"Решение традиционного детектора: схожесть {sim:.2f} "
                          f"{'≥' if r.decision else '<'} {self.high if r.decision else self.low:.2f}.",
                prompt_id="-", model="lexical", latency_s=0.0, source="lexical",
            )
        self.llm_calls += self.judge.n_repeats
        return self.judge.judge(code1, code2, language)


def simulate_offline(sims: Sequence[float], y_true: Sequence[bool], llm_pred: Sequence[Optional[bool]],
                     llm_latency: Sequence[float], low: float, high: float) -> Dict[str, float]:
    """Оценка двухэтапной схемы по уже сохранённым ответам LLM (без повторных вызовов).

    Возвращает F1, долю пар, ушедших в LLM, сокращение вызовов и времени относительно
    схемы «LLM для всех пар»."""
    pred, calls, t_llm = [], 0, 0.0
    for s, p, lat in zip(sims, llm_pred, llm_latency):
        r = route(s, low, high)
        if r.decision is None:
            pred.append(p)
            calls += 1
            t_llm += lat
        else:
            pred.append(r.decision)
    n = len(sims)
    full_time = sum(llm_latency)
    sc = confusion(y_true, pred)
    return {
        "low": low, "high": high, "f1": round(sc.f1, 3), "precision": round(sc.precision, 3),
        "recall": round(sc.recall, 3), "llm_share": round(calls / n, 3) if n else 0.0,
        "calls_saved": round(1 - calls / n, 3) if n else 0.0,
        # при нулевых задержках (заглушка) экономия времени приравнивается к экономии вызовов
        "time_saved": round(1 - t_llm / full_time, 3) if full_time > 0 else (round(1 - calls / n, 3) if n else 0.0),
    }


def lexical_only(sims: Sequence[float], y_true: Sequence[bool], threshold: float):
    """Базовая линия: только традиционный детектор с порогом threshold."""
    return confusion(y_true, [s >= threshold for s in sims])
