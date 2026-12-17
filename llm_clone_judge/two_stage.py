"""Двухэтапная схема «традиционный детектор -> LLM-судья для неоднозначных пар».

Авторы статьи отмечают высокую стоимость вызовов LLM и предлагают сокращать
число пар, передаваемых модели, с помощью существующих детекторов клонов.
Здесь в роли традиционного детектора — лексическая схожесть по нормализованным
токенам (как детекторы класса SourcererCC/NiCad): пары с sim >= high считаются
клонами, пары с sim < low — неклонами, остальные передаются LLM-судье.
"""
# ^ Описание модуля: сначала дешёвая схожесть, модель — только для сомнительных пар.

# Разрешает подсказки типов в старых версиях Python.
from __future__ import annotations

# Модуль времени. В этом файле не используется — остался от прежней версии.
import time
# dataclass — способ коротко описать «запись» с полями (как структура в C).
from dataclasses import dataclass
# Подсказки типов: Callable — функция, Dict — словарь, Optional[X] — «X или None».
from typing import Callable, Dict, List, Optional, Sequence

# Судья на основе модели и результат его работы (урок 4).
from .judge import LLMJudge, Verdict
# Подсчёт матрицы ошибок и метрик precision, recall, F1.
from .metrics import confusion
# Лексическая схожесть (урок 2).
from .similarity import lexical_similarity


# @dataclass сам создаёт конструктор Route(decision, stage).
@dataclass
# Результат маршрутизации: что решено и на какой стадии.
class Route:
    decision: Optional[bool]  # None -> требуется LLM
    stage: str  # 'lexical-clone', 'lexical-nonclone', 'llm'


# Решает по одному числу схожести, куда отправить пару.
def route(sim: float, low: float, high: float) -> Route:
    # Схожесть не ниже верхнего порога — уверенно считаем клоном.
    if sim >= high:
        # Решение «клон», модель не нужна.
        return Route(True, "lexical-clone")
    # Схожесть строго ниже нижнего порога — уверенно считаем НЕ клоном.
    if sim < low:
        # Решение «не клон», модель не нужна.
        return Route(False, "lexical-nonclone")
    # Иначе пара сомнительная: решения нет (None), отправляем модели.
    return Route(None, "llm")


# Полный двухэтапный детектор: лексическая стадия + судья-модель.
class TwoStageDetector:
    # Конструктор: судья и два порога (по умолчанию 0.2 и 0.9; в экспериментах передаются 0 и 0.6).
    def __init__(self, judge: LLMJudge, low: float = 0.2, high: float = 0.9):
        # Проверяем, что пороги разумные: 0 <= low <= high <= 1 (1e-9 — допуск на погрешность дробей).
        if not 0.0 <= low <= high <= 1.0 + 1e-9:
            # Иначе сразу сообщаем об ошибке, а не считаем ерунду.
            raise ValueError("Нужно 0 <= low <= high <= 1")
        # Запоминаем судью, которого будем звать для сомнительных пар.
        self.judge = judge
        # Запоминаем оба порога.
        self.low, self.high = low, high
        # Счётчик обращений к модели — чтобы потом посчитать экономию.
        self.llm_calls = 0

    # Главный метод: пара фрагментов -> вердикт.
    def detect(self, code1: str, code2: str, language: str = "java") -> Verdict:
        # Считаем схожесть с теми же настройками нормализации, что и у судьи.
        sim = lexical_similarity(code1, code2, language, self.judge.normalize_literals)
        # Решаем, куда отправить пару.
        r = route(sim, self.low, self.high)
        # Если решение уже принято на первой стадии...
        if r.decision is not None:
            # ...возвращаем готовый вердикт, не вызывая модель.
            return Verdict(
                # Итог (клон / не клон), схожесть; оценки модели и типа клона нет.
                is_clone=r.decision, lexical_similarity=sim, llm_similarity=None, clone_type=None,
                # Голосов нет, уверенность полная (1.0).
                votes=[], agreement=1.0,
                # Текстовое пояснение: какая схожесть и с каким порогом сравнили.
                rationale=f"Решение традиционного детектора: схожесть {sim:.2f} "
                          f"{'≥' if r.decision else '<'} {self.high if r.decision else self.low:.2f}.",
                # Служебные поля: промпта не было, «модель» — лексическая, время 0, источник — лексика.
                prompt_id="-", model="lexical", latency_s=0.0, source="lexical",
            )  # конец Verdict
        # Сюда попадаем только для сомнительных пар: учитываем, сколько раз спросим модель.
        self.llm_calls += self.judge.n_repeats
        # Передаём пару судье-модели и возвращаем его вердикт.
        return self.judge.judge(code1, code2, language)


# Оценивает двухэтапную схему по ответам модели, сохранённым заранее (без новых вызовов модели).
def simulate_offline(sims: Sequence[float], y_true: Sequence[bool], llm_pred: Sequence[Optional[bool]],
                     llm_latency: Sequence[float], low: float, high: float) -> Dict[str, float]:
    """Оценка двухэтапной схемы по уже сохранённым ответам LLM (без повторных вызовов).

    Возвращает F1, долю пар, ушедших в LLM, сокращение вызовов и времени относительно
    схемы «LLM для всех пар»."""
    # pred — итоговые решения схемы, calls — сколько пар ушло к модели, t_llm — суммарное время модели.
    pred, calls, t_llm = [], 0, 0.0
    # Идём по парам: s — схожесть, p — сохранённый ответ модели, lat — время этого ответа.
    for s, p, lat in zip(sims, llm_pred, llm_latency):
        # Решаем, куда пошла бы пара.
        r = route(s, low, high)
        # Если пара сомнительная...
        if r.decision is None:
            # ...берём сохранённый ответ модели,
            pred.append(p)
            # ...считаем вызов,
            calls += 1
            # ...и прибавляем его время.
            t_llm += lat
        # Иначе решение принято лексически...
        else:
            # ...и его мы и записываем.
            pred.append(r.decision)
    # Общее число пар.
    n = len(sims)
    # Время схемы «модель для всех пар» — сумма времени всех ответов.
    full_time = sum(llm_latency)
    # Матрица ошибок: сравниваем решения схемы с правильными метками.
    sc = confusion(y_true, pred)
    # Возвращаем словарь с результатами (числа округлены до 3 знаков).
    return {
        # Пороги и метрики качества.
        "low": low, "high": high, "f1": round(sc.f1, 3), "precision": round(sc.precision, 3),
        # Полнота и доля пар, отправленных модели (при n = 0 — ноль, чтобы не делить на ноль).
        "recall": round(sc.recall, 3), "llm_share": round(calls / n, 3) if n else 0.0,
        # Доля сэкономленных вызовов = 1 − доля пар, ушедших к модели.
        "calls_saved": round(1 - calls / n, 3) if n else 0.0,
        # при нулевых задержках (заглушка) экономия времени приравнивается к экономии вызовов
        "time_saved": round(1 - t_llm / full_time, 3) if full_time > 0 else (round(1 - calls / n, 3) if n else 0.0),
    }  # конец словаря результатов


# Базовая линия для сравнения: только лексический детектор с одним порогом, без модели.
def lexical_only(sims: Sequence[float], y_true: Sequence[bool], threshold: float):
    """Базовая линия: только традиционный детектор с порогом threshold."""
    # Клон, если схожесть не ниже порога; считаем матрицу ошибок.
    return confusion(y_true, [s >= threshold for s in sims])
