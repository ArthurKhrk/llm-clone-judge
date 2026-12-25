"""Выборка пар из набора ConPlag (Slobodkin, Sadovnikov, 2023) для экспериментов с LLM-судьёй.

ConPlag — 911 размеченных пар решений олимпиадных задач Codeforces на Java
(251 пара со списыванием, 660 без него) в двух версиях: сырой (version_1)
и без шаблонного кода (version_2). Архив: https://zenodo.org/records/7332790.

Скрипт делает три файла в формате прототипа (JSONL, по строке на пару):
  data/conplag_raw.jsonl    — 160 пар, сырая версия;
  data/conplag_clean.jsonl  — те же 160 пар без шаблонов;
  data/conplag_rq2.jsonl    — 32 из них (сырая версия) для опыта с согласованностью.
И ещё data/conplag_all_lexical.csv — схожесть всех 911 пар в обеих версиях
(по ней пороги двухэтапной схемы выбираются на парах, не вошедших в выборку).

Правила выборки:
  1. Пара допускается, если каждый файл не длиннее 1500 лексем, а оба файла вместе
     не длиннее 14 000 символов: так запрос гарантированно помещается в контекст модели.
  2. По 80 пар каждого класса. Внутри класса пары берутся равномерно по диапазонам
     схожести сырой версии (не больше 16 списанных и 27 честных пар на диапазон;
     в диапазоне [1.0] — не больше 14 списанных, чтобы получилось ровно 80).
     Так в выборку попадают и редкие трудные пары: похожие, но честные.
  3. Случайность фиксирована (seed = 42), выборка воспроизводится.

Запуск:  python experiments/make_conplag_sample.py <папка, куда распакован conplag.zip>
"""
# Аннотации типов как строки — чтобы работали и на старых версиях Python.
from __future__ import annotations

# csv — чтение labels.csv и запись таблицы схожести; json — запись JSONL.
import csv
import json
# random — воспроизводимая случайная выборка; sys — аргументы командной строки и пути.
import random
import sys
# defaultdict — словарь, который сам создаёт пустой список для нового ключа.
from collections import defaultdict
# Path — удобная работа с путями к файлам.
from pathlib import Path

# Корень проекта — папка на уровень выше этого скрипта.
ROOT = Path(__file__).resolve().parents[1]
# Добавляем корень в пути поиска модулей, чтобы импортировать пакет прототипа.
sys.path.insert(0, str(ROOT))

# Лексемы с нормализацией имён (ID) — те же, что считает судья.
from llm_clone_judge.normalize import normalize_tokens  # noqa: E402
# Коэффициент Левенштейна по лексемам и метка диапазона схожести.
from llm_clone_judge.similarity import similarity_bin, token_ratio  # noqa: E402

# Ограничения длины: лексем в одном файле и символов в двух файлах вместе.
MAX_TOKENS, MAX_CHARS = 1500, 14000
# Сколько пар каждого класса берём в основную выборку.
PER_LABEL = 80
# Потолок пар на диапазон схожести: для списанных (True) и честных (False) пар.
CAP = {True: 16, False: 27}
# Отдельный потолок для списанных пар с полным совпадением лексем (диапазон [1.0]).
CAP_IDENTICAL = 14
# Сколько пар каждого класса берём в опыт с согласованностью (RQ2).
RQ2_PER_LABEL = 16
# Зерно генератора случайных чисел — для воспроизводимости.
SEED = 42


# Читает один файл решения; редкие неверные байты заменяются, а не роняют скрипт.
def read_code(path: Path) -> str:
    # Открываем как UTF-8 и возвращаем текст целиком.
    return path.read_text(encoding="utf-8", errors="replace")


# Загружает пару (код 1, код 2) из папки версии набора: version_1 или version_2.
def load_pair(versions: Path, version: int, a: str, b: str) -> tuple:
    # Папка пары называется «<id1>_<id2>», в ней лежат оба решения: <id1>.java и <id2>.java.
    d = versions / f"version_{version}" / f"{a}_{b}"
    # Возвращаем тексты обоих решений.
    return read_code(d / f"{a}.java"), read_code(d / f"{b}.java")


# Главная функция: читает набор, считает схожесть, делает выборку и пишет файлы.
def main(conplag_dir: str) -> None:
    # Папка versions внутри распакованного архива ConPlag.
    versions = Path(conplag_dir) / "versions"
    # Разметка: sub1, sub2, problem (номер задачи), verdict (1 — списано, 0 — нет).
    with open(versions / "labels.csv", encoding="utf-8") as f:
        # Читаем все строки разметки в список словарей.
        labels = list(csv.DictReader(f))

    # Здесь соберём сведения о каждой паре в обеих версиях.
    info = []
    # Проходим по всем 911 парам.
    for row in labels:
        # Идентификаторы двух решений и метка пары.
        a, b, label = row["sub1"], row["sub2"], row["verdict"] == "1"
        # Запись о паре: id, задача, метка.
        rec = {"id": f"{a}_{b}", "sub1": a, "sub2": b, "problem": int(row["problem"]), "label": label}
        # Для каждой версии: 1 — сырая, 2 — без шаблонов.
        for v, name in ((1, "raw"), (2, "clean")):
            # Загружаем код пары в этой версии.
            c1, c2 = load_pair(versions, v, a, b)
            # Нормализованные лексемы обоих решений.
            t1, t2 = normalize_tokens(c1, "java"), normalize_tokens(c2, "java")
            # Сохраняем код, длины и схожесть.
            rec[name] = {"code1": c1, "code2": c2, "tok1": len(t1), "tok2": len(t2),
                         "chars": len(c1) + len(c2), "sim": round(token_ratio(t1, t2), 6)}
        # Добавляем пару в общий список.
        info.append(rec)

    # Таблица схожести всех пар (для подбора порогов на парах вне выборки).
    with open(ROOT / "data" / "conplag_all_lexical.csv", "w", encoding="utf-8", newline="") as f:
        # Пишем CSV с заголовком.
        w = csv.writer(f)
        # Заголовок таблицы.
        w.writerow(["id", "problem", "label", "sim_raw", "sim_clean", "tok_max_raw", "chars_raw"])
        # По строке на пару.
        for r in info:
            # Метка — 1/0, схожесть — в обеих версиях, длина — для сырой версии.
            w.writerow([r["id"], r["problem"], int(r["label"]), r["raw"]["sim"], r["clean"]["sim"],
                        max(r["raw"]["tok1"], r["raw"]["tok2"]), r["raw"]["chars"]])

    # Допустимые пары: ограничение длины проверяем по сырой версии (она длиннее).
    ok = [r for r in info
          if max(r["raw"]["tok1"], r["raw"]["tok2"]) <= MAX_TOKENS and r["raw"]["chars"] <= MAX_CHARS]
    # Печатаем, сколько пар прошло ограничение длины.
    print(f"Пар всего: {len(info)}; допустимых по длине: {len(ok)} "
          f"(списано {sum(r['label'] for r in ok)}, честно {sum(not r['label'] for r in ok)})")

    # Генератор случайных чисел с фиксированным зерном.
    rng = random.Random(SEED)
    # Раскладываем допустимые пары по ячейкам «метка × диапазон схожести (сырая версия)».
    cells = defaultdict(list)
    # Проходим по допустимым парам.
    for r in ok:
        # Ключ ячейки — метка и диапазон.
        cells[(r["label"], similarity_bin(r["raw"]["sim"]))].append(r)
    # Итоговая выборка.
    sample = []
    # Обходим ячейки в постоянном порядке, чтобы результат не зависел от порядка словаря.
    for (label, b) in sorted(cells, key=lambda k: (not k[0], k[1])):
        # Пары этой ячейки в постоянном порядке (по id), затем перемешиваем с зерном.
        group = sorted(cells[(label, b)], key=lambda r: r["id"])
        # Перемешивание делает выбор внутри ячейки случайным, но воспроизводимым.
        rng.shuffle(group)
        # Потолок ячейки: особый для списанных пар с полным совпадением.
        cap = CAP_IDENTICAL if (label and b == "[1.0]") else CAP[label]
        # Берём не больше потолка.
        sample += group[:cap]
    # Проверяем, что получилось ровно по 80 пар каждого класса.
    for label in (True, False):
        # Считаем пары этого класса.
        n = sum(r["label"] == label for r in sample)
        # Если не 80 — правила выборки нужно пересмотреть.
        assert n == PER_LABEL, f"класс {label}: {n} пар вместо {PER_LABEL}"

    # Подвыборка для опыта с согласованностью: по 16 пар каждого класса.
    rq2 = []
    # Для каждого класса —
    for label in (True, False):
        # его пары из основной выборки в постоянном порядке,
        group = sorted((r for r in sample if r["label"] == label), key=lambda r: r["id"])
        # и случайные 16 из них.
        rq2 += rng.sample(group, RQ2_PER_LABEL)

    # Пишет набор пар в JSONL в формате прототипа.
    def write(path: Path, pairs, version: str, dataset: str) -> None:
        # Открываем файл на запись в UTF-8.
        with open(path, "w", encoding="utf-8") as f:
            # По строке на пару.
            for r in pairs:
                # Код и схожесть нужной версии.
                v = r[version]
                # Строка JSON: поля, которые понимает load_pairs, плюс номер задачи.
                f.write(json.dumps({"id": r["id"], "code1": v["code1"], "code2": v["code2"],
                                    "label": r["label"], "language": "java", "dataset": dataset,
                                    "similarity": v["sim"], "problem": r["problem"]},
                                   ensure_ascii=False) + "\n")
        # Сообщаем, что записано.
        print(f"{path.relative_to(ROOT)}: {len(pairs)} пар")

    # Основная выборка — в двух версиях; подвыборка RQ2 — в сырой версии.
    # Имя набора в поле dataset совпадает с именем файла: по нему журнал ответов связывается с набором.
    write(ROOT / "data" / "conplag_raw.jsonl", sample, "raw", "conplag_raw")
    write(ROOT / "data" / "conplag_clean.jsonl", sample, "clean", "conplag_clean")
    write(ROOT / "data" / "conplag_rq2.jsonl", rq2, "raw", "conplag_raw")


# Точка входа: путь к распакованному архиву передаётся первым аргументом.
if __name__ == "__main__":
    # Без аргумента — подсказка, как запускать.
    if len(sys.argv) != 2:
        # Печатаем подсказку из строки документации и выходим с ошибкой.
        sys.exit(__doc__)
    # Запускаем выборку.
    main(sys.argv[1])
