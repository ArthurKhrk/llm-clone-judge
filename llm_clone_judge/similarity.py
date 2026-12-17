"""Коэффициент Левенштейна по нормализованным токенам (как в Zhu et al., 2025).

ratio(A, B) = (max(|A|, |B|) - LevTS(A, B)) / max(|A|, |B|),
где LevTS — редакционное расстояние между последовательностями токенов.
"""
from __future__ import annotations

from typing import List, Sequence, Tuple

from .normalize import normalize_tokens

# Диапазоны схожести статьи: [0,0.2), [0.2,0.4), [0.4,0.6), [0.6,0.8), [0.8,1.0), [1.0]
BINS: Tuple[Tuple[float, float], ...] = (
    (0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.0), (1.0, 1.0),
)


def levenshtein(a: Sequence[str], b: Sequence[str]) -> int:
    """Редакционное расстояние (вставка, удаление, замена — по 1), O(|a|·|b|) по времени, O(min) по памяти."""
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ta in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, tb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ta != tb))
        prev = cur
    return prev[-1]


def levenshtein_matrix(a: Sequence[str], b: Sequence[str]) -> List[List[int]]:
    """Полная матрица d[i][j] — расстояние между первыми i токенами a и первыми j токенами b.

    Нужна для пошагового разбора алгоритма (отчёт, тесты); в расчётах используется
    экономная по памяти функция levenshtein(), дающая тот же результат d[|a|][|b|]."""
    d = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a) + 1):
        d[i][0] = i                      # удалить i токенов
    for j in range(len(b) + 1):
        d[0][j] = j                      # вставить j токенов
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            d[i][j] = min(d[i - 1][j] + 1,                        # удаление a_i
                          d[i][j - 1] + 1,                        # вставка b_j
                          d[i - 1][j - 1] + (a[i - 1] != b[j - 1]))  # замена или совпадение
    return d


def token_ratio(a: Sequence[str], b: Sequence[str]) -> float:
    m = max(len(a), len(b))
    if m == 0:
        return 1.0
    return (m - levenshtein(a, b)) / m


def lexical_similarity(code1: str, code2: str, language: str = "java", normalize_literals: bool = False) -> float:
    return token_ratio(
        normalize_tokens(code1, language, normalize_literals),
        normalize_tokens(code2, language, normalize_literals),
    )


def similarity_bin(sim: float) -> str:
    """Метка диапазона схожести в стиле статьи."""
    if sim >= 1.0:
        return "[1.0]"
    for lo, hi in BINS[:-1]:
        if lo <= sim < hi:
            return f"[{lo:.1f},{hi:.1f})"
    return "[0.0,0.2)"
