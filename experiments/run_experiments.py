"""Запуск экспериментов RQ1, RQ2 и двухэтапной схемы.

Примеры:
  # дымовой прогон всего конвейера на демо-наборе с заглушкой вместо LLM
  python experiments/run_experiments.py rq1 --models mock --data data/conplag_raw.jsonl --per-cell 2 --out results/smoke

  # RQ1 на выборке из ConPlag: все пары файлов (--per-cell 0), шесть шаблонов
  python experiments/run_experiments.py rq1 --models ollama:llama3.1:8b ollama:mistral:7b \
      --data data/conplag_raw.jsonl data/conplag_clean.jsonl --per-cell 0 --prompts P0 P1 P2 P3 P4 P5 --out results/rq1

  # RQ2: 32 пары, 5 повторов, температуры 0 и 0.3
  python experiments/run_experiments.py rq2 --models ollama:mistral:7b --data data/conplag_rq2.jsonl \
      --per-cell 0 --prompts P0 P1 P2 P3 --repeats 5 --temperatures 0 0.3 --out results/rq2

  # двухэтапная схема по журналу ответов RQ1 (без новых вызовов LLM)
  python experiments/run_experiments.py two-stage --responses results/rq1/responses.jsonl \
      --model ollama:mistral:7b --prompt P0 --dataset conplag_raw --out results/two_stage
"""
# ^ Строка документации с примерами запуска. На работу не влияет.
# Скрипт — общий «пульт» экспериментов. У него три команды (подкоманды):
#   rq1       — точность судьи (RQ1): разные модели × промпты × наборы данных;
#   rq2       — устойчивость ответов (RQ2): повторы при разных температурах;
#   two-stage — двухэтапная схема по уже сохранённому журналу ответов (без новых вызовов модели).

# Разрешает подсказки типов в «новом» стиле на старых версиях Python 3.
from __future__ import annotations

# argparse — разбор параметров командной строки.
import argparse
# sys — для добавления корня проекта в пути поиска модулей.
import sys
# Path — удобная работа с путями.
from pathlib import Path

# ROOT — корень проекта (папка на уровень выше experiments/).
ROOT = Path(__file__).resolve().parents[1]
# Добавляем корень в пути поиска, чтобы работал import llm_clone_judge.
sys.path.insert(0, str(ROOT))

# MockClient — «заглушка» вместо настоящей модели; make_client — создать клиента по строке вида «ollama:mistral:7b».
from llm_clone_judge.connectors import MockClient, make_client  # noqa: E402
# load_pairs — чтение пар; stratified_sample — выборка поровну из каждой ячейки «диапазон схожести × метка».
from llm_clone_judge.datasets import load_pairs, stratified_sample  # noqa: E402
# PROMPTS — словарь шаблонов промптов P0–P3.
from llm_clone_judge.prompts import PROMPTS  # noqa: E402
# Функции, которые выполняют сами эксперименты и записывают таблицы.
from llm_clone_judge.runner import run_rq1, run_rq2, run_two_stage_offline  # noqa: E402
# lexical_similarity — лексическая схожесть двух фрагментов (нужна заглушке).
from llm_clone_judge.similarity import lexical_similarity  # noqa: E402


# Создаёт «модель-заглушку» для проверки, что весь конвейер работает, без настоящей LLM.
def demo_mock() -> MockClient:
    # Строка документации функции (описание для человека, на работу не влияет):
    """Заглушка для проверки конвейера: отвечает по лексической схожести с шумом.
    Её числа НЕ являются результатами LLM и в отчёт не идут."""
    # random — генератор случайных чисел (для «шума» в ответах).
    import random
    # re — регулярные выражения: ими вырезаем два фрагмента кода из текста промпта.
    import re
    # Генератор с фиксированным зерном 0 — при каждом запуске одни и те же «случайные» ответы.
    rng = random.Random(0)

    # Функция, которая «отвечает» на промпт вместо модели.
    def responder(prompt, temperature, n):
        # Находим в промпте блоки code1:{...} и code2:{...}; re.S — точка совпадает и с переводом строки.
        blocks = re.findall(r"code[12]:\n\{(.*?)\}(?:\ncode2:|\n|$)", prompt, re.S)
        # Если нашли ровно два блока — считаем их схожесть, иначе берём 0,5.
        sim = lexical_similarity(blocks[0], blocks[1]) if len(blocks) == 2 else 0.5
        # Вероятность ответа «да»: растёт со схожестью, ограничена отрезком от 0 до 1.
        p_yes = min(1.0, max(0.0, (sim - 0.35) * 2))
        # Бросаем «монетку» и отвечаем в том же формате, что и настоящая модель.
        return "Result: yes" if rng.random() < p_yes else "Result: no"

    # Оборачиваем функцию-ответчик в клиента с именем «mock».
    return MockClient(responder=responder, name="mock")


# Превращает список строк-описаний моделей в список клиентов.
def clients(specs):
    # «mock» — заглушка, всё остальное — настоящий клиент (например, Ollama).
    return [demo_mock() if s == "mock" else make_client(s) for s in specs]


# Загружает наборы данных и при необходимости делает из каждого выборку.
def load_sets(paths, per_cell):
    # Словарь «имя набора -> список пар».
    sets = {}
    # Перебираем переданные файлы.
    for p in paths:
        # Читаем пары из файла.
        pairs = load_pairs(p)
        # Имя набора = имя файла без расширения; если per_cell > 0 — берём выборку, иначе весь набор.
        sets[Path(p).stem] = stratified_sample(pairs, per_cell) if per_cell else pairs
        # Печатаем, сколько пар взято.
        print(f"{Path(p).stem}: {len(sets[Path(p).stem])} пар")
    # Возвращаем словарь наборов.
    return sets


# Преобразует параметр температуры: слово «max» оставляем как есть, остальное — в число.
def temp_arg(v):
    # «max» означает максимальную температуру конкретной модели.
    return v if v == "max" else float(v)


# Главная функция: разбор параметров и запуск нужного эксперимента.
def main():
    # Разборщик параметров.
    ap = argparse.ArgumentParser()
    # Подкоманды (rq1, rq2, two-stage); выбранная запишется в поле cmd; без подкоманды — ошибка.
    sub = ap.add_subparsers(dest="cmd", required=True)
    # У rq1 и rq2 общие параметры — добавляем их в цикле.
    for name in ("rq1", "rq2"):
        # Создаём подкоманду.
        s = sub.add_parser(name)
        # --models: одна или несколько моделей (обязательно).
        s.add_argument("--models", nargs="+", required=True)
        # --data: один или несколько файлов с парами (обязательно).
        s.add_argument("--data", nargs="+", required=True)
        # --prompts: какие промпты использовать (по умолчанию все P0–P3).
        s.add_argument("--prompts", nargs="+", default=list(PROMPTS))
        # --per-cell: сколько пар брать на ячейку выборки; 0 — весь набор.
        s.add_argument("--per-cell", type=int, default=0, help="0 — весь набор")
        # --out: папка для результатов (обязательно).
        s.add_argument("--out", type=Path, required=True)
    # Только у rq1: одна температура (по умолчанию 0,3).
    sub.choices["rq1"].add_argument("--temperature", type=float, default=0.3)
    # Только у rq2: число повторов одного запроса (по умолчанию 5).
    sub.choices["rq2"].add_argument("--repeats", type=int, default=5)
    # Только у rq2: список температур (по умолчанию 0, 0,3 и максимальная).
    sub.choices["rq2"].add_argument("--temperatures", nargs="+", type=temp_arg, default=[0.0, 0.3, "max"])
    # Подкоманда two-stage — расчёт двухэтапной схемы по журналу.
    t = sub.add_parser("two-stage")
    # --responses: путь к журналу ответов (responses.jsonl).
    t.add_argument("--responses", type=Path, required=True)
    # --model: какую модель брать из журнала; --prompt: какой промпт (по умолчанию P2).
    t.add_argument("--model", required=True); t.add_argument("--prompt", default="P2")
    # --dataset: какой набор данных; --out: папка результатов.
    t.add_argument("--dataset", required=True); t.add_argument("--out", type=Path, required=True)
    # --low: перебираемые значения нижнего порога.
    t.add_argument("--low", nargs="+", type=float, default=[0.1, 0.2, 0.3, 0.4])
    # --high: перебираемые значения верхнего порога.
    t.add_argument("--high", nargs="+", type=float, default=[0.7, 0.8, 0.9, 1.0])
    # Читаем параметры.
    a = ap.parse_args()

    # Команда rq1: опрашиваем модели по всем наборам и промптам.
    if a.cmd == "rq1":
        # run_rq1 сам пишет журнал ответов и таблицы в папку --out и возвращает строки итоговой таблицы.
        rows = run_rq1(clients(a.models), load_sets(a.data, a.per_cell), a.prompts, a.temperature, a.out)
    # Команда rq2: проверка устойчивости.
    elif a.cmd == "rq2":
        # Загружаем наборы.
        sets = load_sets(a.data, a.per_cell)
        # Сливаем пары всех наборов в один общий список.
        pairs = [p for v in sets.values() for p in v]
        # Запускаем повторы при разных температурах.
        rows = run_rq2(clients(a.models), pairs, a.prompts, a.temperatures, a.repeats, a.out)
    # Иначе — команда two-stage.
    else:
        # Перебираем пороги low/high по сохранённым ответам, модель заново не вызывается.
        rows = run_two_stage_offline(a.responses, a.model, a.prompt, a.dataset, a.low, a.high, a.out)
    # Печатаем строки результата на экран.
    for r in rows:
        # Одна строка — словарь.
        print(r)
    # Сообщаем, куда записаны таблицы.
    print(f"Результаты: {a.out}")


# Срабатывает только при прямом запуске файла.
if __name__ == "__main__":
    # Запуск главной функции.
    main()
