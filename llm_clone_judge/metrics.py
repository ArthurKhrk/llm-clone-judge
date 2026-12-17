"""Метрики качества и согласованности."""
# ^ Строка документации модуля. Здесь считается, насколько хорошо судья угадывает клоны
#   (точность, полнота, F1) и насколько он стабилен, если задать один вопрос несколько раз.

# Разрешает писать подсказки типов вроде List[Optional[bool]] без ошибок в старых версиях Python 3.
from __future__ import annotations

# defaultdict — словарь, который сам создаёт значение для нового ключа (удобно для группировки).
from collections import defaultdict
# dataclass — короткое описание класса-«контейнера» с полями.
from dataclasses import dataclass
# Подсказки типов: словарь, перебираемое, список, «или None», последовательность, кортеж.
# (Iterable здесь импортирован, но нигде не используется — это безвредный «лишний» импорт.)
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


# @dataclass сам создаёт конструктор Scores(tp, fp, tn, fn, unknown).
@dataclass
# Класс «матрица ошибок» — четыре счётчика исходов плюс число нераспознанных ответов.
class Scores:
    # TP (true positive) — это клон, и судья сказал «клон» (верное «да»).
    tp: int
    # FP (false positive) — это НЕ клон, а судья сказал «клон» (ложная тревога).
    fp: int
    # TN (true negative) — не клон, и судья сказал «не клон» (верное «нет»).
    tn: int
    # FN (false negative) — это клон, а судья сказал «не клон» (пропуск).
    fn: int
    # Сколько ответов модели не удалось распознать как «да» или «нет».
    unknown: int

    # @property — можно писать scores.precision без скобок, как будто это поле.
    @property
    # Точность (precision): какая доля ответов «клон» оказалась правильной.
    def precision(self) -> float:
        # TP / (TP + FP); если судья ни разу не сказал «клон», делить не на что — возвращаем 0.
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0

    # Вычисляемое свойство, как и выше.
    @property
    # Полнота (recall): какую долю настоящих клонов судья нашёл.
    def recall(self) -> float:
        # TP / (TP + FN); если настоящих клонов в выборке нет — возвращаем 0.
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0

    # Вычисляемое свойство, как и выше.
    @property
    # F1 — одно число, объединяющее точность и полноту (их «среднее гармоническое»).
    def f1(self) -> float:
        # Сначала берём точность и полноту.
        p, r = self.precision, self.recall
        # F1 = 2·P·R / (P + R); если обе равны нулю — F1 = 0 (чтобы не делить на ноль).
        return 2 * p * r / (p + r) if p + r else 0.0

    # Превратить результат в словарь — одну «строку таблицы» для вывода или сохранения в файл.
    def as_row(self) -> Dict[str, float]:
        # Счётчики как есть, а точность, полноту и F1 округляем до 3 знаков после запятой.
        return {"tp": self.tp, "fp": self.fp, "tn": self.tn, "fn": self.fn, "unknown": self.unknown,
                "precision": round(self.precision, 3), "recall": round(self.recall, 3), "f1": round(self.f1, 3)}  # продолжение словаря: метрики


# Посчитать матрицу ошибок: y_true — правильные ответы, y_pred — ответы судьи (True/False/None).
def confusion(y_true: Sequence[bool], y_pred: Sequence[Optional[bool]], unknown_as: Optional[bool] = None) -> Scores:
    """Нераспознанные ответы (None) по умолчанию исключаются из подсчёта, как у авторов статьи
    (это подтверждено пересчётом их табл. 3). unknown_as=False — считать их ответом «нет».
    Число нераспознанных сохраняется в поле unknown в любом случае."""
    # Обнуляем все пять счётчиков одной строкой.
    tp = fp = tn = fn = unk = 0
    # Идём парами: t — правильный ответ, p — ответ судьи для той же пары кода.
    for t, p in zip(y_true, y_pred):
        # Если судья не дал понятного ответа —
        if p is None:
            # — увеличиваем счётчик нераспознанных
            unk += 1
            # и подставляем вместо None значение unknown_as (по умолчанию тоже None).
            p = unknown_as
            # Если подставлять нечего —
            if p is None:
                # — пропускаем эту пару: она не попадает ни в TP, ни в FP, ни в TN, ни в FN.
                continue
        # Клон и сказано «клон» -> верное «да».
        if t and p:
            tp += 1  # +1 к верным «да»
        # Клон, но сказано «не клон» -> пропуск.
        elif t and not p:
            fn += 1  # +1 к пропускам
        # Не клон, но сказано «клон» -> ложная тревога.
        elif not t and p:
            fp += 1  # +1 к ложным тревогам
        # Оставшийся случай: не клон и сказано «не клон» -> верное «нет».
        else:
            tn += 1  # +1 к верным «нет»
    # Упаковываем счётчики в объект Scores.
    return Scores(tp, fp, tn, fn, unk)


# Посчитать метрики отдельно для каждого диапазона схожести (bins[i] — диапазон i-й пары, например «[0.4,0.5)»).
def scores_by_bin(y_true, y_pred, bins: Sequence[str]) -> Dict[str, Scores]:
    # Для каждого диапазона заводим пару списков: ([правильные ответы], [ответы судьи]).
    groups: Dict[str, Tuple[List, List]] = defaultdict(lambda: ([], []))
    # Перебираем одновременно правильный ответ, ответ судьи и диапазон каждой пары.
    for t, p, b in zip(y_true, y_pred, bins):
        # Правильный ответ кладём в первый список своего диапазона,
        groups[b][0].append(t)
        # а ответ судьи — во второй.
        groups[b][1].append(p)
    # Для каждого диапазона (по порядку названий) считаем матрицу ошибок.
    return {b: confusion(t, p) for b, (t, p) in sorted(groups.items())}


# Согласованность@k: насколько модель «стабильна», если спросить одно и то же k раз.
def consistency_at_k(runs: List[List[Optional[bool]]], k: int) -> float:
    """Доля пар, для которых первые k ответов совпадают (runs[i] — ответы i-й пары)."""
    # Берём только пары, у которых есть хотя бы k ответов, и оставляем первые k из них.
    eligible = [r[:k] for r in runs if len(r) >= k]
    # Если подходящих пар нет —
    if not eligible:
        # — возвращаем 0, чтобы не делить на ноль.
        return 0.0
    # set(r) — набор различных ответов; если он из одного элемента, все k ответов одинаковы.
    # Делим число таких пар на число всех подходящих пар. (None тоже считается «ответом».)
    return sum(1 for r in eligible if len(set(r)) == 1) / len(eligible)


# Кривая согласованности: значения consistency@k для k = 2, 3, …, max_k.
def consistency_curve(runs: List[List[Optional[bool]]], max_k: int = 5) -> Dict[int, float]:
    # Словарь {k: доля согласованных пар}, округлённая до 3 знаков.
    return {k: round(consistency_at_k(runs, k), 3) for k in range(2, max_k + 1)}


# Размах F1 по повторам: насколько сильно меняется качество от запуска к запуску.
def f1_range_over_repeats(y_true: Sequence[bool], runs: List[List[Optional[bool]]]) -> Tuple[float, List[float]]:
    """F1 по каждой j-й попытке и их размах (max - min), как в табл. 7 статьи."""
    # Число попыток — минимальная длина среди всех пар (чтобы у каждой пары был j-й ответ).
    # Внимание: при пустом списке runs функция min() выдаст ошибку.
    n = min(len(r) for r in runs)
    # Для каждой попытки j собираем j-е ответы всех пар и считаем F1 этой попытки.
    f1s = [confusion(y_true, [r[j] for r in runs]).f1 for j in range(n)]
    # Возвращаем (наибольший F1 − наименьший F1, список всех F1); если попыток нет — размах 0.
    return (max(f1s) - min(f1s) if f1s else 0.0), f1s
