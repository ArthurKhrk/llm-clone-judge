"""Эксперимент 7: входные данные для выбора конфигурации судьи на наборе ConPlag.

По журналу ответов RQ1 (эксперимент 3) и таблице согласованности RQ2 (эксперимент 4) строит:
  1. screening.csv — 12 конфигураций «модель × шаблон» (схема «модель для всех пар»):
     F1 на двух версиях ConPlag (нераспознанный ответ считается ответом «нет»),
     согласованность cons@5 при T = 0,3 и T = 0 и отметку, лучше ли конфигурация
     детектора «только схожесть» на обеих версиях;
  2. judge_configs.xml и judge_configs.json — модель выбора в формате DecisionModel: каждая из 12 конфигураций
     в 21 варианте схемы (модель для всех пар и двухэтапная схема с порогами
     θl ∈ {0; 0,2; 0,3; 0,4}, θh ∈ {0,6; 0,7; 0,8; 0,9; 1,0}) — 252 альтернативы
     с критериями f1_raw ↑, f1_clean ↑, llm_share ↓ (средняя доля пар, ушедших к модели).
Затем выбор делает команда  python -m llm_clone_judge pareto ...  (см. README).

Почему нераспознанный ответ считается «нет»: в задаче проверки работ пара без вердикта
не попадает к преподавателю, то есть это пропуск. Правило авторов статьи (исключать такие
ответы) удобно для сравнения моделей, но для выбора судьи завышает F1 у моделей,
которые часто не дают ответа.

Запуск:
  python experiments/decision_conplag.py --rq1 <responses.jsonl RQ1> --rq2 <rq2_consistency.csv> --out <папка>
"""
# Аннотации типов как строки — для совместимости со старыми версиями Python.
from __future__ import annotations

# argparse — аргументы; csv — таблицы; json — журнал ответов; sys — пути импорта.
import argparse
import csv
import json
import sys
# defaultdict — словарь списков по ключу; Path — пути к файлам.
from collections import defaultdict
from pathlib import Path
# ElementTree — запись XML модели выбора.
from xml.etree import ElementTree as ET

# Корень проекта, чтобы импортировать пакет прототипа.
ROOT = Path(__file__).resolve().parents[1]
# Добавляем корень в пути поиска модулей.
sys.path.insert(0, str(ROOT))

# Расчёт двухэтапной схемы по сохранённым ответам (без новых вызовов модели).
from llm_clone_judge.two_stage import simulate_offline  # noqa: E402

# Детектор «только схожесть» с порогом, выбранным на парах вне выборки (эксперимент 2):
# F1 на 160 парах выборки для сырой версии и версии без шаблонов.
LEXICAL_F1 = {"conplag_raw": 0.675, "conplag_clean": 0.780}
# Сетка порогов двухэтапной схемы: нижний θl и верхний θh.
LOWS = (0.0, 0.2, 0.3, 0.4)
HIGHS = (0.6, 0.7, 0.8, 0.9, 1.0)
# Короткие имена моделей для имён альтернатив.
SHORT = {"ollama:mistral:7b": "Mistral", "ollama:llama3.1:8b": "Llama31"}
# Две версии набора.
DATASETS = ("conplag_raw", "conplag_clean")


# Читает число из CSV, где десятичный разделитель — запятая.
def num(v: str) -> float:
    # «0,875» -> 0.875.
    return float(str(v).replace(",", "."))


# Считает F1 и долю вызовов модели для одной схемы на одной версии набора.
def scheme_scores(recs, low: float, high: float) -> dict:
    # Схожесть, метки и ответы модели; нераспознанный ответ (None) считаем ответом «нет».
    sims = [r["similarity"] for r in recs]
    y = [r["label"] for r in recs]
    pred = [bool(r["verdict"]) for r in recs]
    # Время ответов — нужно функции расчёта, в выборе не участвует.
    lat = [r["latency_s"] for r in recs]
    # Двухэтапная схема по журналу: пары вне полосы [low, high) решает схожесть.
    o = simulate_offline(sims, y, pred, lat, low, high)
    # Возвращаем F1 и долю пар, ушедших к модели.
    return {"f1": round(o["f1"], 3), "llm_share": round(o["llm_share"], 3)}


# Главная функция.
def main(rq1: str, rq2: str, out: str) -> None:
    # Ответы RQ1, сгруппированные по (модель, шаблон, версия набора); берём первый повтор.
    groups = defaultdict(list)
    # Читаем журнал построчно.
    with open(rq1, encoding="utf-8") as f:
        # Одна строка — один ответ модели.
        for line in f:
            # Пропускаем пустые строки.
            if line.strip():
                # Разбираем JSON.
                r = json.loads(line)
                # В RQ1 повтор один (repeat = 0), но проверим на всякий случай.
                if r["repeat"] == 0:
                    # Кладём ответ в свою группу.
                    groups[(r["model"], r["prompt"], r["dataset"])].append(r)
    # Согласованность cons@5 из RQ2: ключ (модель, шаблон, температура).
    cons = {}
    # Таблица RQ2: разделитель «;», UTF-8 с BOM.
    with open(rq2, encoding="utf-8-sig") as f:
        # По строке на (модель, шаблон, температура).
        for r in csv.DictReader(f, delimiter=";"):
            # Запоминаем cons@5.
            cons[(r["model"], r["prompt"], num(r["temperature"]))] = num(r["cons@5"])

    # Папка результатов.
    out_dir = Path(out)
    # Создаём её.
    out_dir.mkdir(parents=True, exist_ok=True)
    # Все пары (модель, шаблон), которые есть в журнале, в постоянном порядке.
    configs = sorted({(m, p) for (m, p, _) in groups}, key=lambda k: (SHORT[k[0]] != "Mistral", k[1]))

    # Шаг 1: отбор конфигураций по сравнению с детектором «только схожесть».
    screening = []
    # Для каждой конфигурации —
    for m, p in configs:
        # F1 схемы «модель для всех пар» (верхний порог выше 1 — ни одна пара не решается схожестью).
        f1 = {d: scheme_scores(groups[(m, p, d)], 0.0, 1.01)["f1"] for d in DATASETS}
        # Лучше ли детектора по схожести на обеих версиях.
        better = all(f1[d] > LEXICAL_F1[d] for d in DATASETS)
        # Строка таблицы; cons@5 есть только для шаблонов, прогнанных в RQ2 (P0–P3).
        screening.append({"model": m, "prompt": p, "f1_raw": f1["conplag_raw"], "f1_clean": f1["conplag_clean"],
                          "cons5_T0.3": cons.get((m, p, 0.3), ""), "cons5_T0": cons.get((m, p, 0.0), ""),
                          "лучше_детектора_по_схожести": "да" if better else "нет"})
        # Печатаем строку для контроля.
        print(screening[-1])
    # Запись таблицы отбора.
    with open(out_dir / "screening.csv", "w", encoding="utf-8-sig", newline="") as f:
        # Заголовок — ключи строки.
        w = csv.DictWriter(f, fieldnames=list(screening[0]), delimiter=";")
        # Заголовок и строки.
        w.writeheader()
        w.writerows(screening)

    # Шаг 2: модель выбора — 12 конфигураций × 21 схема.
    root = ET.Element("DecisionModel")
    # Раздел критериев.
    crits = ET.SubElement(root, "Criteria")
    # Три критерия: F1 на двух версиях (максимизировать) и доля вызовов модели (минимизировать).
    for name, goal in (("f1_raw", "maximize"), ("f1_clean", "maximize"), ("llm_share", "minimize")):
        # Описание критерия в формате DecisionModel.
        c = ET.SubElement(crits, "Criterion", name=name, type="absolute", goal=goal)
        # Шкала от 0 до 1.
        ET.SubElement(c, "MinValue").text = "0"
        ET.SubElement(c, "MaxValue").text = "1"
    # Раздел альтернатив.
    alts = ET.SubElement(root, "Alternatives")
    # Схемы: «all» — модель для всех пар; остальные — двухэтапная с порогами.
    schemes = [("all", 0.0, 1.01)] + [(f"2st_{lo:g}_{hi:g}", lo, hi) for lo in LOWS for hi in HIGHS]
    # Номер альтернативы.
    n = 0
    # Для каждой конфигурации и схемы —
    for m, p in configs:
        for tag, lo, hi in schemes:
            # считаем критерии на обеих версиях,
            s = {d: scheme_scores(groups[(m, p, d)], lo, hi) for d in DATASETS}
            # добавляем альтернативу с именем вида Mistral_P0_2st_0.3_0.7.
            n += 1
            a = ET.SubElement(alts, "Alternative", id=str(n), name=f"{SHORT[m]}_{p}_{tag}")
            # F1 на сырой версии и без шаблонов.
            ET.SubElement(a, "f1_raw").text = str(s["conplag_raw"]["f1"])
            ET.SubElement(a, "f1_clean").text = str(s["conplag_clean"]["f1"])
            # Доля вызовов — среднее по двум версиям (пороги одни и те же, а схожесть у версий разная).
            ET.SubElement(a, "llm_share").text = str(round((s["conplag_raw"]["llm_share"]
                                                            + s["conplag_clean"]["llm_share"]) / 2, 3))
    # Записываем XML.
    ET.ElementTree(root).write(out_dir / "judge_configs.xml", encoding="utf-8", xml_declaration=True)
    # Та же модель выбора в JSON — её читает classroom_check.py при пересчёте по журналу.
    doc = {"description": "Выбор конфигурации LLM-судьи на ConPlag: 2 модели x 6 шаблонов x 21 схема "
                          "(all — модель для всех пар; 2st_<θl>_<θh> — двухэтапная схема)",
           # Критерии: имя и направление.
           "criteria": [{"name": c.get("name"), "goal": c.get("goal")} for c in crits],
           # Альтернативы: имя и оценки по критериям.
           "alternatives": [{"name": a.get("name"), "scores": {e.tag: float(e.text) for e in a}} for a in alts]}
    # Запись JSON в UTF-8 с отступами.
    (out_dir / "judge_configs.json").write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    # Сообщаем итог.
    print(f"Альтернатив: {n}; файлы: screening.csv, judge_configs.xml, judge_configs.json в {out_dir}")


# Точка входа.
if __name__ == "__main__":
    # Разбор аргументов.
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    # Журнал RQ1, таблица RQ2 и папка для результатов.
    ap.add_argument("--rq1", required=True)
    ap.add_argument("--rq2", required=True)
    ap.add_argument("--out", required=True)
    # Запуск.
    a = ap.parse_args()
    main(a.rq1, a.rq2, a.out)
