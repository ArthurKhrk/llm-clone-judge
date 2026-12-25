"""Часть экспериментов, не требующая LLM: лексическая схожесть, базовая линия
«только детектор» и доля пар, которую двухэтапная схема передаёт LLM.

python experiments/lexical_baseline.py data/conplag_raw.jsonl --out results/lexical_conplag_raw
"""
# ^ Строка документации: что считает скрипт и пример запуска. На работу не влияет.
# Скрипт работает БЕЗ языковой модели: только лексическая схожесть и пороги.
# Читает: файл с парами кода (JSONL/JSON/CSV). Пишет: три CSV-таблицы в папку --out.

# argparse — разбор параметров командной строки.
import argparse
# sys — нужен, чтобы добавить корень проекта в пути поиска модулей.
import sys
# defaultdict — словарь, который сам создаёт пустой список для нового ключа.
from collections import defaultdict
# Path — удобная работа с путями к файлам.
from pathlib import Path

# parents[1] — папка на уровень выше experiments/, то есть корень проекта; добавляем её, чтобы работал import llm_clone_judge.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# load_pairs — чтение пар кода из файла (noqa: E402 — «импорт не в начале файла, так и задумано»).
from llm_clone_judge.datasets import load_pairs  # noqa: E402
# write_csv — запись списка словарей в CSV-таблицу.
from llm_clone_judge.runner import write_csv  # noqa: E402
# lexical_only — качество «только детектора» при одном пороге; route — куда отправить пару (клон / не клон / модели).
from llm_clone_judge.two_stage import lexical_only, route  # noqa: E402


# Главная функция скрипта.
def main():
    # Создаём разборщик параметров командной строки.
    ap = argparse.ArgumentParser()
    # Обязательный параметр data — путь к файлу с парами; --out — папка результатов (по умолчанию results/lexical).
    ap.add_argument("data"); ap.add_argument("--out", type=Path, default=Path("results/lexical"))
    # Читаем параметры, переданные пользователем.
    a = ap.parse_args()
    # Загружаем пары кода из файла.
    pairs = load_pairs(a.data)
    # Схожесть каждой пары: берётся из файла или считается, если в файле её нет.
    sims = [p.ensure_similarity() for p in pairs]
    # Правильные ответы (метки): True — клон, False — не клон.
    y = [p.label for p in pairs]

    # Группы схожестей по типу клона (Type-1, Type-2, ... или «не клон»).
    by_type = defaultdict(list)
    # Идём одновременно по парам и их схожестям.
    for p, s in zip(pairs, sims):
        # Если тип клона не указан — пара считается «не клоном».
        by_type[p.clone_type or "не клон"].append(s)
    # Для каждой группы: число пар, минимальная, средняя и максимальная схожесть (округлено до 3 знаков).
    type_rows = [{"group": k, "n": len(v), "sim_min": round(min(v), 3), "sim_mean": round(sum(v) / len(v), 3),
                  # Максимум и конец описания строки; группы перебираются в алфавитном порядке.
                  "sim_max": round(max(v), 3)} for k, v in sorted(by_type.items())]

    # Таблица «только детектор»: качество при разных порогах.
    base_rows = []
    # Перебираем пороги от 0,5 до 1,0.
    for th in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        # Пара — клон, если схожесть не ниже порога; считаем точность, полноту, F1.
        s = lexical_only(sims, y, th)
        # Строка таблицы: порог и все метрики (** «распаковывает» словарь метрик в этот словарь).
        base_rows.append({"threshold": th, **s.as_row()})

    # Таблица маршрутизации двухэтапной схемы: сколько пар уйдёт модели при разных порогах.
    route_rows = []
    # Нижний порог: ниже него пара точно «не клон».
    for lo in (0.2, 0.3, 0.4):
        # Верхний порог: не ниже него пара точно «клон».
        for hi in (0.8, 0.9, 1.0):
            # Для каждой пары решаем, куда она пойдёт.
            st = [route(s, lo, hi) for s in sims]
            # Пары без решения (None) — сомнительные, их отправили бы модели.
            to_llm = sum(r.decision is None for r in st)
            # ошибки, которые детектор делает сам (до LLM) — нижняя граница потерь качества
            # Считаем пары, где детектор сам принял решение, и оно не совпало с правильной меткой.
            err = sum(1 for r, t in zip(st, y) if r.decision is not None and r.decision != t)
            # Строка таблицы: пороги, число и доля пар для модели, доля сэкономленных вызовов...
            route_rows.append({"low": lo, "high": hi, "to_llm": to_llm, "llm_share": round(to_llm / len(sims), 3),
                               # ...и число ошибок детектора.
                               "calls_saved": round(1 - to_llm / len(sims), 3), "detector_errors": err})
    # Записываем таблицу схожести по типам клонов.
    write_csv(type_rows, a.out / "similarity_by_type.csv")
    # Записываем таблицу «только детектор».
    write_csv(base_rows, a.out / "lexical_only.csv")
    # Записываем таблицу маршрутизации двухэтапной схемы.
    write_csv(route_rows, a.out / "two_stage_routing.csv")
    # Дублируем все три таблицы на экран.
    for rows in (type_rows, base_rows, route_rows):
        # Каждую строку таблицы печатаем как словарь.
        for r in rows:
            # Печать одной строки.
            print(r)
        # Пустая строка между таблицами.
        print()


# Срабатывает только при прямом запуске файла (не при импорте).
if __name__ == "__main__":
    # Запуск главной функции.
    main()
