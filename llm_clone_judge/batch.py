"""Пакетная обработка набора пар и сравнение результата с эталоном.

Вход: файл пар любого объёма в формате JSON, JSONL или CSV (поля id, code1, code2,
language; label — необязательно). Выход: JSON с результатом по каждой паре и сводкой.

Режимы:
  * model = "none" — только лексический детектор (полностью детерминирован, LLM не нужна):
    sim >= high -> клон, sim < low -> не клон, иначе пара помечается route = "llm" и
    вердикт не выносится. Этот режим используется для эталонной проверки.
  * model = "ollama:<модель>" / "openai:<модель>" / "mock" — двухэтапная схема с LLM-судьёй.
"""
# ^ Описание модуля простыми словами:
#   берём файл с МНОГИМИ парами фрагментов кода, по каждой паре выносим решение и пишем всё в один JSON.
#   Вход — файл .json / .jsonl / .csv; у каждой пары: id (номер), code1 и code2 (два фрагмента),
#   language (язык), label (правильный ответ «клон / не клон», если он известен).
#   Режим "none": работает только счётчик схожести, без модели. Результат всегда одинаковый,
#   поэтому его удобно сверять с эталонным файлом. Пары «посередине» остаются без решения.
#   Режим с моделью: сомнительные пары дополнительно отправляются LLM-судье.

# Разрешает подсказки типов в старых версиях Python.
from __future__ import annotations

# json — запись результата в файл JSON и чтение эталона.
import json
# time — замер общего времени обработки.
import time
# Path — удобная работа с путями к файлам (создать папку, прочитать/записать текст).
from pathlib import Path
# Подсказки типов: словарь, список, «значение или None».
from typing import Dict, List, Optional

# Фабрика коннекторов: по строке вроде "ollama:mistral:7b" создаёт клиента модели.
from .connectors import make_client
# CodePair — одна пара фрагментов; load_pairs — чтение пар из файла.
from .datasets import CodePair, load_pairs
# LLM-судья: опрашивает модель и выносит вердикт по паре.
from .judge import LLMJudge
# confusion — подсчёт матрицы ошибок и метрик (точность, полнота, F1).
from .metrics import confusion
# lexical_similarity — схожесть пары (0..1); similarity_bin — в какой диапазон она попадает.
from .similarity import lexical_similarity, similarity_bin
# route — первый этап двухэтапной схемы: решает по схожести, «клон», «не клон» или «спросить модель».
from .two_stage import route

SIM_TOLERANCE = 1e-6  # допуск при сравнении схожести с эталоном
# ^ 0.000001: дробные числа могут чуть отличаться из-за округления, такие крошечные различия не считаем ошибкой.


# Главная функция модуля: обработать список пар.
# Параметры: model — какую модель звать ("none" = никакую); prompt — вариант промпта P0–P3;
# temperature — «случайность» ответов; repeats — сколько раз спрашивать модель по одной паре;
# low и high — нижний и верхний пороги схожести для первого этапа.
def run_batch(pairs: List[CodePair], model: str = "none", prompt: str = "P2", temperature: float = 0.0,
              repeats: int = 1, low: float = 0.0, high: float = 0.6) -> Dict:
    """Обрабатывает список пар и возвращает словарь, готовый к записи в JSON."""
    # Сначала судьи нет.
    judge = None
    # Если модель указана (не "none") —
    if model != "none":
        # создаём клиента модели и судью с нужным промптом, температурой и числом повторов.
        judge = LLMJudge(make_client(model), prompt, temperature, repeats)
    # Сюда соберём по одной строке-словарю на каждую пару.
    rows = []
    # Засекаем время начала.
    t0 = time.perf_counter()
    # Идём по всем парам.
    for p in pairs:
        # Считаем лексическую схожесть двух фрагментов (0 — совсем разные, 1 — одинаковые).
        sim = lexical_similarity(p.code1, p.code2, p.language)
        r = route(sim, low, high)  # первый этап: лексический фильтр
        # ^ r.decision: True (клон), False (не клон) или None (сомнительно); r.stage — кто решил.
        # Строка результата для этой пары: номер, язык, правильный ответ, схожесть (6 знаков после запятой),
        # диапазон схожести, кто принял решение, само решение; голоса и обоснование модели пока пустые.
        row = {"id": p.id, "language": p.language, "label": p.label,
               "similarity": round(sim, 6), "bin": similarity_bin(sim), "route": r.stage,
               "verdict": r.decision, "votes": [], "rationale": ""}
        if r.decision is None and judge is not None:  # второй этап: LLM-судья для неоднозначных пар
            # Спрашиваем судью-модель про эту пару.
            v = judge.judge(p.code1, p.code2, p.language)
            # Заменяем в строке вердикт на решение модели, добавляем голоса, обоснование (не длиннее 500 символов)
            # и время ответа модели (3 знака после запятой).
            row.update(verdict=v.is_clone, votes=v.votes, rationale=v.rationale[:500],
                       latency_s=round(v.latency_s, 3))
        # Добавляем строку пары в общий список.
        rows.append(row)
    # Отбираем пары, по которым решение есть (вердикт не None).
    decided = [r for r in rows if r["verdict"] is not None]
    # Сводка по всему файлу.
    summary = {
        # Сколько всего пар.
        "pairs": len(rows),
        # Сколько решил сам детектор (маршрут не "llm"). sum по True/False считает количество True.
        "decided_by_detector": sum(r["route"] != "llm" for r in rows),
        # Сколько пар оказались сомнительными и были отправлены (или отправились бы) модели.
        "sent_to_llm": sum(r["route"] == "llm" for r in rows),
        # Сколько пар признано клонами.
        "clones": sum(r["verdict"] is True for r in rows),
        # Сколько пар признано НЕ клонами.
        "not_clones": sum(r["verdict"] is False for r in rows),
        # Сколько осталось без решения (в режиме "none" — все сомнительные пары).
        "undecided": len(rows) - len(decided),
        # Сколько секунд заняла обработка (3 знака после запятой).
        "seconds": round(time.perf_counter() - t0, 3),
    }  # конец summary
    # Из решённых пар оставляем те, у которых известен правильный ответ (label).
    labelled = [r for r in decided if r["label"] is not None]
    if labelled:  # метрики считаются, только если во входном файле есть разметка
        # Сравниваем правильные ответы с нашими решениями: получаем матрицу ошибок и метрики.
        s = confusion([r["label"] for r in labelled], [r["verdict"] for r in labelled])
        # Кладём метрики (точность, полнота, F1 и т. д.) в сводку.
        summary["metrics_on_decided"] = s.as_row()
    # Возвращаем итог из трёх частей: настройки запуска, сводка и строки по каждой паре.
    return {"settings": {"model": model, "prompt": prompt, "temperature": temperature,
                         "repeats": repeats, "low": low, "high": high},
            "summary": summary, "pairs": rows}


# Сверка нашего результата с эталонным файлом (заранее сохранённым «правильным» выходом).
def compare_with_reference(result: Dict, reference: Dict) -> List[str]:
    """Сравнивает результат с эталоном: схожесть, маршрут и вердикт каждой пары.
    Возвращает список расхождений (пустой — результат совпал с эталоном)."""
    # Список найденных расхождений (текстом).
    diffs = []
    # Эталонные пары в виде словаря «номер пары -> строка», чтобы быстро искать по номеру.
    ref = {r["id"]: r for r in reference["pairs"]}
    # То же для нашего результата.
    got = {r["id"]: r for r in result["pairs"]}
    # Идём по всем номерам, встречающимся хотя бы в одном из двух файлов (объединение множеств), по порядку.
    for pid in sorted(set(ref) | set(got)):
        # a — наша строка, b — эталонная (None, если такой пары там нет).
        a, b = got.get(pid), ref.get(pid)
        # Если пара есть только в одном из файлов —
        if a is None or b is None:
            # записываем, где её не хватает.
            diffs.append(f"пара {pid}: {'нет в результате' if a is None else 'нет в эталоне'}")
            # Дальше эту пару не сравниваем — переходим к следующей.
            continue
        # Если схожесть отличается больше, чем на допуск —
        if abs(a["similarity"] - b["similarity"]) > SIM_TOLERANCE:
            # записываем расхождение по схожести.
            diffs.append(f"пара {pid}: схожесть {a['similarity']} ≠ {b['similarity']}")
        # Отдельно сверяем маршрут (кто решил) и вердикт (что решили).
        for key in ("route", "verdict"):
            # Если значения различаются —
            if a[key] != b[key]:
                # записываем расхождение.
                diffs.append(f"пара {pid}: {key} {a[key]} ≠ {b[key]}")
    # Пустой список = полное совпадение с эталоном.
    return diffs


# Эту функцию вызывает cli.py, когда пользователь пишет команду batch. args — разобранные параметры командной строки.
def batch_main(args) -> int:
    """Точка входа для команды CLI `batch`."""
    # Читаем пары из входного файла (формат определяется по расширению: .json, .jsonl, .csv).
    pairs = load_pairs(args.input)
    # Обрабатываем все пары с параметрами из командной строки.
    result = run_batch(pairs, args.model, args.prompt, args.temperature, args.repeats, args.low, args.high)
    # Путь к выходному файлу.
    out = Path(args.out)
    # Создаём папку для него, если её ещё нет (parents=True — вместе со всеми родительскими; exist_ok — не ругаться, если есть).
    out.parent.mkdir(parents=True, exist_ok=True)
    # Записываем результат в JSON: ensure_ascii=False — русские буквы как есть; indent=2 — с отступами, чтобы удобно читать.
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    # Короткое имя для сводки.
    s = result["summary"]
    # Печатаем сводку одной строкой (три f-строки склеиваются в одну).
    print(f"Пар: {s['pairs']}; решил детектор: {s['decided_by_detector']}; отправлено модели: {s['sent_to_llm']}; "
          f"клонов: {s['clones']}; не клонов: {s['not_clones']}; без решения: {s['undecided']}; "
          f"время: {s['seconds']} с -> {out}")
    # Если метрики были посчитаны (во входе была разметка) —
    if "metrics_on_decided" in s:
        # берём их
        m = s["metrics_on_decided"]
        # и печатаем точность (P), полноту (R) и F1.
        print(f"Метрики по решённым парам: P = {m['precision']}, R = {m['recall']}, F1 = {m['f1']}")
    # Если указан параметр --check (путь к эталону) —
    if args.check:
        # читаем эталонный JSON.
        reference = json.loads(Path(args.check).read_text(encoding="utf-8"))
        # Сравниваем с нашим результатом.
        diffs = compare_with_reference(result, reference)
        # Если расхождения есть —
        if diffs:
            # сообщаем, что проверка провалена, и сколько расхождений.
            print(f"ПРОВЕРКА НЕ ПРОЙДЕНА: {len(diffs)} расхождений с эталоном {args.check}")
            # Показываем не больше первых 20, чтобы не засорять экран.
            for d in diffs[:20]:
                # Каждое — с отступом в два пробела.
                print("  " + d)
            # Код возврата 1 = «ошибка» (так скрипты и CI понимают, что проверка не прошла).
            return 1
        # Расхождений нет — сообщаем об успехе.
        print(f"ПРОВЕРКА ПРОЙДЕНА: результат совпадает с эталоном {args.check}")
    # Код возврата 0 = «всё хорошо».
    return 0
