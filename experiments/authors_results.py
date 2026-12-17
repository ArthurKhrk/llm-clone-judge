"""Анализ сырых ответов авторов (LLM4CCD/results/*.csv) без новых вызовов LLM.

1) Проверка метрик прототипа: F1 по ответам авторов на CN-random и BCB-random
   сравнивается с таблицей 3 статьи (совпадение подтверждает корректность расчёта).
2) Двухэтапная схема для всех пяти моделей статьи: по вердиктам авторов и LCSSim
   считается F1 и доля пар, переданных LLM, при разных порогах low/high.

Формат results/<модель>_<набор>_prompt<N>_T<темп>_OSN<k>.csv: строка = индекс пары,
далее k вердиктов True/False/None.

python experiments/authors_results.py --root <...>/LLM4CCD --out results/authors
"""
# ^ Строка документации: что делает скрипт и формат входных файлов. На работу не влияет.
# Это «Эксперимент 1»: мы берём готовые ответы моделей, которые авторы статьи выложили
# в архиве (Zenodo), и считаем по ним F1 своим кодом. Если числа совпали с таблицей 3
# статьи — значит, наш подсчёт метрик правильный.
# Читает: <root>/results/*.csv (ответы) и <root>/<набор>testCase.json (правильные метки и LCSSim).
# Пишет: три CSV в папку --out.

# argparse — разбор параметров командной строки.
import argparse
# csv — чтение CSV-файлов с ответами авторов.
import csv
# json — чтение файлов testCase.json.
import json
# re — регулярные выражения: разбираем имя файла на части (модель, набор, промпт...).
import re
# sys — чтобы добавить корень проекта в пути поиска модулей.
import sys
# Path — работа с путями.
from pathlib import Path

# Добавляем корень проекта (папка выше experiments/) в пути поиска модулей.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# confusion — считает матрицу ошибок (TP, FP, TN, FN) и из неё точность, полноту, F1.
from llm_clone_judge.metrics import confusion  # noqa: E402
# write_csv — запись таблицы в CSV (разделитель «;», десятичная запятая — для русского Excel).
from llm_clone_judge.runner import write_csv  # noqa: E402
# lexical_only — «только детектор» с одним порогом; simulate_offline — двухэтапная схема по готовым ответам.
from llm_clone_judge.two_stage import lexical_only, simulate_offline  # noqa: E402

# У авторов промпты пронумерованы 0..7; нам нужны четыре, и мы зовём их P0–P3.
PROMPT_OF = {0: "P0", 3: "P1", 4: "P2", 7: "P3"}
# Имена наборов у авторов -> наши имена. Берём два «random»-набора на Java.
SETS = {"Java-random": "cn_random", "JavaBCB-random": "bcb_random"}
# Значения F1 из таблицы 3 статьи (набор CN-random): ключ — (модель, промпт).
PAPER_F1_CN = {  # табл. 3 статьи, CN-random
    # Модель o3-mini, промпты P0–P3.
    ("o3-mini", "P0"): 0.943, ("o3-mini", "P1"): 0.873, ("o3-mini", "P2"): 0.929, ("o3-mini", "P3"): 0.864,
    # Модель gpt-4o.
    ("gpt-4o", "P0"): 0.899, ("gpt-4o", "P1"): 0.772, ("gpt-4o", "P2"): 0.805, ("gpt-4o", "P3"): 0.729,
    # Модель gpt-4o-mini.
    ("gpt-4o-mini", "P0"): 0.832, ("gpt-4o-mini", "P1"): 0.363, ("gpt-4o-mini", "P2"): 0.376, ("gpt-4o-mini", "P3"): 0.345,
    # Модель mistral.
    ("mistral", "P0"): 0.474, ("mistral", "P1"): 0.877, ("mistral", "P2"): 0.934, ("mistral", "P3"): 0.908,
    # Модель llama3.1.
    ("llama3.1", "P0"): 0.548, ("llama3.1", "P1"): 0.758, ("llama3.1", "P2"): 0.730, ("llama3.1", "P3"): 0.751,
}  # конец словаря PAPER_F1_CN (5 моделей × 4 промпта = 20 чисел)
# Шаблон имени файла ответов: <модель>_<набор>_prompt<N>_T<температура>_OSN<число повторов>.csv.
# (?P<имя>...) — именованная часть, потом её можно достать как m["имя"].
NAME = re.compile(r"^(?P<model>.+)_(?P<ds>[^_]+)_prompt(?P<p>\d+)_T(?P<t>[\d.]+)_OSN(?P<k>\d+)\.csv$")


# Превращает текст ответа из CSV в True / False / None.
def parse(v):
    # Убираем пробелы по краям.
    v = v.strip()
    # «True» -> да (клон), «False» -> нет, всё остальное (например, «None») -> нераспознанный ответ.
    return True if v == "True" else False if v == "False" else None


# Читает один CSV с ответами: возвращает словарь «номер пары -> ответ».
def read_verdicts(path: Path) -> dict:
    # Словарь результатов.
    out = {}
    # Открываем файл.
    with path.open(encoding="utf-8") as f:
        # Перебираем строки CSV (каждая строка — список значений).
        for row in csv.reader(f):
            # Берём только строки, где первое поле — номер пары (так отсеивается заголовок и пустые строки).
            if row and row[0].strip().isdigit():
                # Берём ПЕРВЫЙ вердикт (row[1]); если вердиктов нет — None.
                out[int(row[0])] = parse(row[1]) if len(row) > 1 else None
    # Возвращаем словарь.
    return out


# Главная функция.
def main():
    # Разборщик параметров.
    ap = argparse.ArgumentParser()
    # --root — папка LLM4CCD из архива авторов (обязательно).
    ap.add_argument("--root", type=Path, required=True)
    # --out — куда писать таблицы.
    ap.add_argument("--out", type=Path, default=Path("results/authors"))
    # Читаем параметры.
    a = ap.parse_args()

    # для каждой (модель, набор, промпт) при T=0.3 берём файл OSN1, иначе первый повтор из OSN5
    # chosen: ключ (модель, набор, промпт) -> путь к выбранному файлу.
    chosen = {}
    # Перебираем все CSV в папке results в алфавитном порядке.
    for p in sorted((a.root / "results").glob("*.csv")):
        # Пробуем разобрать имя файла по шаблону.
        m = NAME.match(p.name)
        # Пропускаем файл, если имя не подошло, набор не наш, промпт не из четырёх нужных или температура не 0,3.
        if not m or m["ds"] not in SETS or int(m["p"]) not in PROMPT_OF or m["t"] != "0.3":
            # Переходим к следующему файлу.
            continue
        # Ключ: модель, набор и наше имя промпта.
        key = (m["model"], m["ds"], PROMPT_OF[int(m["p"])])
        # Запоминаем первый попавшийся файл, но файл с OSN1 (один повтор) всегда имеет приоритет.
        if key not in chosen or m["k"] == "1":
            # Сохраняем путь.
            chosen[key] = p

    # Три таблицы: проверка F1, полная сетка порогов двухэтапной схемы, лучшие пороги.
    check_rows, ts_rows, best_rows = [], [], []
    # Перебираем выбранные файлы.
    for (model, ds, pid), path in sorted(chosen.items()):
        # Читаем описание пар набора (правильные метки ifClone и схожесть LCSSim).
        cases = json.loads((a.root / f"{ds}testCase.json").read_text(encoding="utf-8"))
        # Читаем ответы модели.
        ver = read_verdicts(path)
        # Номера пар, для которых есть ответ.
        idx = [i for i in range(len(cases)) if i in ver]
        # Правильные метки: ifClone хранится как «0»/«1» -> превращаем в False/True.
        y = [bool(int(cases[i]["ifClone"])) for i in idx]
        # Схожесть по версии авторов (LCSSim) — по ней работает двухэтапная схема.
        sims = [float(cases[i]["LCSSim"]) for i in idx]
        # Ответы модели в том же порядке.
        pred = [ver[i] for i in idx]
        # Метрики, где нераспознанные ответы просто не учитываются.
        s2 = confusion(y, pred)  # нераспознанные исключены (как у авторов)
        # Метрики, где нераспознанные ответы считаются ответом «нет».
        s = confusion(y, pred, unknown_as=False)  # нераспознанные -> «нет»
        # Число из статьи — только для набора Java-random (CN-random), для BCB его нет.
        paper = PAPER_F1_CN.get((model, pid)) if ds == "Java-random" else None
        # Строка проверочной таблицы: модель, набор, промпт, файл, число пар...
        check_rows.append({"model": model, "dataset": SETS[ds], "prompt": pid, "file": path.name, "n": len(idx),
                           # ...число нераспознанных ответов и два варианта F1...
                           "unknown": s.unknown, "f1_none_as_no": round(s.f1, 3), "f1_none_excluded": round(s2.f1, 3),
                           # ...точность и полнота...
                           "precision": round(s2.precision, 3), "recall": round(s2.recall, 3),
                           # ...и F1 из статьи (пусто, если его нет).
                           "f1_paper": paper if paper is not None else ""})
        # Сетка порогов: 5 нижних × 5 верхних = 25 вариантов. Время каждого ответа условно 1,0 (реального нет).
        grid = [simulate_offline(sims, y, pred, [1.0] * len(idx), lo, hi)
                # Перебор нижнего (lo) и верхнего (hi) порогов; hi = 1,01 значит «модель для всех пар».
                for lo in (0.0, 0.1, 0.2, 0.3, 0.4) for hi in (0.6, 0.7, 0.8, 0.9, 1.01)]
        # Каждую точку сетки записываем в таблицу...
        for g in grid:
            # ...добавив модель, набор и промпт.
            ts_rows.append({"model": model, "dataset": SETS[ds], "prompt": pid, **g})
        # Точка «без фильтра»: low = 0 и high = 1,01 — все пары идут модели.
        full = next(g for g in grid if g["low"] == 0.0 and g["high"] == 1.01)
        # Допустимые точки: F1 хуже полного прогона не более чем на 0,01.
        ok = [g for g in grid if g["f1"] >= full["f1"] - 0.01]  # F1 не хуже, чем без фильтра, с допуском 0,01
        # Из допустимых берём ту, где сэкономлено больше всего вызовов модели.
        b = max(ok, key=lambda g: g["calls_saved"])
        # Строка таблицы лучших порогов.
        best_rows.append({"model": model, "dataset": SETS[ds], "prompt": pid, "f1_llm_all": full["f1"],
                          # Найденные пороги, F1 двухэтапной схемы и доля сэкономленных вызовов.
                          "low": b["low"], "high": b["high"], "f1_two_stage": b["f1"], "calls_saved": b["calls_saved"]})

    # Для сравнения добавляем базовую линию «только детектор» (без модели) по каждому набору.
    for ds, name in SETS.items():
        # Читаем все пары набора.
        cases = json.loads((a.root / f"{ds}testCase.json").read_text(encoding="utf-8"))
        # Правильные метки.
        y = [bool(int(c["ifClone"])) for c in cases]
        # Схожесть LCSSim.
        sims = [float(c["LCSSim"]) for c in cases]
        # Перебираем пороги от 0,2 до 0,8.
        for th in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
            # Клон, если схожесть не ниже порога.
            s = lexical_only(sims, y, th)
            # Строка: «модель» — «только детектор», вызовы модели сэкономлены на 100 % (calls_saved = 1,0).
            best_rows.append({"model": "только детектор", "dataset": name, "prompt": f"порог {th}",
                              # low = high = порог; F1 детектора.
                              "f1_llm_all": "", "low": th, "high": th, "f1_two_stage": round(s.f1, 3),
                              # Модель вообще не вызывается.
                              "calls_saved": 1.0})

    # Создаём папку результатов (вместе с родительскими), если её ещё нет.
    a.out.mkdir(parents=True, exist_ok=True)
    # Таблица сверки F1 со статьёй (её читает шаг 5 classroom_check.py).
    write_csv(check_rows, a.out / "authors_rq1_check.csv")
    # Полная сетка порогов двухэтапной схемы.
    write_csv(ts_rows, a.out / "authors_two_stage_grid.csv")
    # Лучшие пороги и базовая линия детектора.
    write_csv(best_rows, a.out / "authors_two_stage_best.csv")
    # Заголовок вывода на экран.
    print("Проверка метрик (CN-random, F1 по ответам авторов против табл. 3 статьи):")
    # Перебираем строки сверки...
    for r in check_rows:
        # ...и печатаем только набор CN-random (для него есть числа статьи).
        if r["dataset"] == "cn_random":
            # Модель, промпт и наш F1...
            print(f"  {r['model']:12s} {r['prompt']}: наш F1 {r['f1_none_excluded']:.3f} "
                  # ...F1 при «нераспознанные = нет» и F1 из статьи...
                  f"(если нераспознанные = «нет»: {r['f1_none_as_no']:.3f}), в статье {r['f1_paper']}, "
                  # ...и число нераспознанных ответов.
                  f"нераспознанных {r['unknown']}")
    # Заголовок второй части вывода.
    print("\nДвухэтапная схема (F1 не хуже полного прогона LLM более чем на 0,01, максимум сэкономленных вызовов):")
    # Печатаем все строки таблицы лучших порогов.
    for r in best_rows:
        # Одна строка — словарь.
        print("  ", r)
    # Сообщаем, куда записаны таблицы.
    print(f"\nТаблицы -> {a.out}")


# Срабатывает только при прямом запуске файла.
if __name__ == "__main__":
    # Запуск главной функции.
    main()
