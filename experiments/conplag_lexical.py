"""Эксперимент 2: лексическая схожесть всех пар ConPlag (без языковой модели).

Читает data/conplag_all_lexical.csv (его делает make_conplag_sample.py) и печатает:
  * среднюю схожесть списанных и независимых пар в двух версиях набора;
  * сколько пар каждого класса лежит выше порогов 0,6 / 0,7 / 0,8 и ниже 0,4;
  * детектор «только схожесть»: порог выбирается по наибольшей F1 на парах,
    не вошедших в выборку, а F1 считается на 160 парах выборки.
Таблицы пишутся в CSV в папку, заданную --out.

Запуск:  python experiments/conplag_lexical.py --out results/lexical_conplag
"""
# Аннотации типов как строки — для совместимости со старыми версиями Python.
from __future__ import annotations

# argparse — разбор аргументов командной строки; csv — чтение и запись таблиц; json — чтение JSONL.
import argparse
import csv
import json
# Path — пути к файлам.
from pathlib import Path

# Корень проекта — папка на уровень выше этого скрипта.
ROOT = Path(__file__).resolve().parents[1]
# Две версии набора: имя столбца со схожестью и подпись для печати.
VERSIONS = (("sim_raw", "сырая"), ("sim_clean", "без шаблонов"))


# F1 детектора «списано, если схожесть ≥ порога» на списке пар.
def f1_at(rows, col: str, th: float) -> float:
    # Верные находки: списанные пары со схожестью не ниже порога.
    tp = sum(r[col] >= th and r["label"] for r in rows)
    # Ложные обвинения: независимые пары со схожестью не ниже порога.
    fp = sum(r[col] >= th and not r["label"] for r in rows)
    # Пропуски: списанные пары ниже порога.
    fn = sum(r[col] < th and r["label"] for r in rows)
    # F1 = 2TP / (2TP + FP + FN); если знаменатель 0 — F1 = 0.
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0


# Главная функция: считает показатели и пишет таблицы.
def main(out: str) -> None:
    # Все 911 пар: id, метка, схожесть в двух версиях.
    with open(ROOT / "data" / "conplag_all_lexical.csv", encoding="utf-8") as f:
        # Приводим метку к bool, схожесть — к числу.
        rows = [{"id": r["id"], "label": r["label"] == "1",
                 "sim_raw": float(r["sim_raw"]), "sim_clean": float(r["sim_clean"])}
                for r in csv.DictReader(f)]
    # Идентификаторы пар, вошедших в выборку из 160 пар.
    with open(ROOT / "data" / "conplag_raw.jsonl", encoding="utf-8") as f:
        # По строке JSON на пару; берём только id.
        sample_ids = {json.loads(line)["id"] for line in f if line.strip()}
    # Пары выборки и остальные пары (по ним выбирается порог).
    sample = [r for r in rows if r["id"] in sample_ids]
    rest = [r for r in rows if r["id"] not in sample_ids]
    # Папка для таблиц.
    out_dir = Path(out)
    # Создаём её, если нет.
    out_dir.mkdir(parents=True, exist_ok=True)

    # Таблица 1: сводка по всем парам.
    summary = []
    # Таблица 2: детектор «только схожесть».
    baseline = []
    # Для каждой версии набора —
    for col, name in VERSIONS:
        # схожесть списанных и независимых пар,
        plag = [r[col] for r in rows if r["label"]]
        indep = [r[col] for r in rows if not r["label"]]
        # строка сводки: средние, число списанных ниже 0,4 и пары выше порогов.
        rec = {"версия": name, "списанных": len(plag), "независимых": len(indep),
               "средняя_списанные": round(sum(plag) / len(plag), 3),
               "средняя_независимые": round(sum(indep) / len(indep), 3),
               "списанных_ниже_0.4": sum(s < 0.4 for s in plag)}
        # Для каждого порога — сколько пар каждого класса не ниже него.
        for th in (0.6, 0.7, 0.8):
            # Списанные пары выше порога.
            rec[f"списанных_>={th}"] = sum(s >= th for s in plag)
            # Независимые пары выше порога — это ложные обвинения первого этапа.
            rec[f"независимых_>={th}"] = sum(s >= th for s in indep)
        # Добавляем строку и печатаем её.
        summary.append(rec)
        print(rec)
        # Перебираем пороги 0,10; 0,11; ...; 1,00 и берём лучший по F1 на парах вне выборки.
        best_f1, best_th = max((f1_at(rest, col, t / 100), t / 100) for t in range(10, 101))
        # Строка таблицы детектора: порог, F1 вне выборки и F1 на выборке.
        b = {"версия": name, "порог": best_th, "f1_вне_выборки": round(best_f1, 3),
             "f1_выборка_160": round(f1_at(sample, col, best_th), 3)}
        # Добавляем и печатаем.
        baseline.append(b)
        print(b)

    # Записывает список словарей в CSV (разделитель «;», UTF-8 с BOM — удобно открывать в Excel).
    def write(name: str, data) -> None:
        # Открываем файл на запись.
        with open(out_dir / name, "w", encoding="utf-8-sig", newline="") as f:
            # Заголовок — ключи первой строки.
            w = csv.DictWriter(f, fieldnames=list(data[0]), delimiter=";")
            # Пишем заголовок и строки.
            w.writeheader()
            w.writerows(data)

    # Сохраняем обе таблицы.
    write("conplag_lexical_summary.csv", summary)
    write("lexical_only_detector.csv", baseline)
    # Сообщаем, куда записано.
    print(f"Таблицы: {out_dir}")


# Точка входа.
if __name__ == "__main__":
    # Разбираем аргументы: папка для результатов.
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    # --out — куда писать таблицы.
    ap.add_argument("--out", default="results/lexical_conplag")
    # Запускаем.
    main(ap.parse_args().out)
