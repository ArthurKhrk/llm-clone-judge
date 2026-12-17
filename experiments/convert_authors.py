"""Конвертация архива авторов (Zenodo 15019503, папка LLM4CCD) в JSONL прототипа.

Исходные *testCase.json содержат пути к файлам и метки, но не сам код. Код берётся из
batchFiles: это запросы, отправленные авторами в OpenAI Batch API (по строке на пару,
custom_id = "<индекс пары>_<повтор>"); из запросов с prompt0 код извлекается по разметке
«code1:\\n{...}\\ncode2:\\n{...}». Схожесть — поле LCSSim авторов (по ней строились диапазоны).
Заодно из batch-файлов извлекаются точные шаблоны P0–P3 -> data/prompts_authors.json.

python experiments/convert_authors.py --root <...>/LLM4CCD --out data
"""
# ^ Строка документации: откуда берутся данные и как запускать. На работу не влияет.
# Простыми словами: в архиве авторов статьи нет отдельных файлов с кодом пар, зато есть
# тексты запросов, которые они отправляли модели. В каждом запросе код обеих частей пары
# стоит между метками «code1:{» и «code2:{». Скрипт вырезает код оттуда и сохраняет пары
# в наш формат JSONL (одна строка = одна пара). Попутно восстанавливает тексты промптов P0–P3.
# Читает: <root>/<набор>testCase.json и <root>/batchFiles/*.jsonl.
# Пишет: <out>/<имя набора>.jsonl и <out>/prompts_authors.json.

# argparse — разбор параметров командной строки.
import argparse
# json — чтение и запись JSON.
import json
# statistics — для расчёта корреляции (насколько наша схожесть «идёт в ногу» со схожестью авторов).
import statistics
# sys — чтобы добавить корень проекта в пути поиска модулей.
import sys
# Counter — счётчик одинаковых элементов; defaultdict — словарь с автосозданием пустого списка.
from collections import Counter, defaultdict
# Path — работа с путями.
from pathlib import Path

# Добавляем корень проекта в пути поиска модулей (для import llm_clone_judge ниже, внутри main).
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Наборы данных авторов, которые конвертируем.
SETS = {  # имя у авторов -> (имя в прототипе, язык)
    # CodeNet, случайная выборка, Java.
    "Java-random": ("cn_random", "java"),
    # BigCloneBench, случайная выборка, Java.
    "JavaBCB-random": ("bcb_random", "java"),
    # CodeNet, выборка «average», Java.
    "Java-average": ("cn_average", "java"),
    # BigCloneBench, выборка «average», Java.
    "JavaBCB-average": ("bcb_average", "java"),
    # CodeNet на языке C.
    "C-random": ("cn_random_c", "c"),
    # CodeNet на C++.
    "C++-random": ("cn_random_cpp", "cpp"),
    # CodeNet на Python.
    "Python-random": ("cn_random_python", "python"),
}  # конец словаря SETS
# Наши имена промптов -> номера промптов у авторов (словарь хранится в одном месте — в prompts.py).
from llm_clone_judge.prompts import AUTHOR_IDS  # noqa: E402
# Метки, между которыми в запросе prompt0 стоит код: начало первого фрагмента, граница между фрагментами, текст после второго.
HEAD, MID, TAIL0 = "code1:\n{", "}\ncode2:\n{", "}\nDo code 1 and code 2"


# Собирает тексты запросов для одного набора и одного промпта: словарь «номер пары -> текст запроса».
def batch_contents(bf: Path, ds: str, prompt: int) -> dict:
    # Строка документации функции (описание для человека, на работу не влияет):
    """index -> текст запроса; берётся группа файлов (модель/T/OSN) с наибольшим покрытием."""
    # Группы файлов: ключ — имя файла без последней части после «_».
    groups = defaultdict(list)
    # Ищем batch-файлы нужного набора и промпта.
    for p in bf.glob(f"*_{ds}_prompt{prompt}_*.jsonl"):
        # rsplit("_", 1)[0] — отрезаем последний кусок имени, чтобы части одной серии попали в одну группу.
        groups[p.name.rsplit("_", 1)[0]].append(p)
    # Лучший найденный словарь (с наибольшим числом пар).
    best = {}
    # Перебираем группы в алфавитном порядке (результат не зависит от порядка файлов на диске).
    for key in sorted(groups):
        # Запросы, собранные из этой группы.
        got = {}
        # Перебираем файлы группы.
        for p in sorted(groups[key]):
            # Читаем файл построчно (каждая строка — один запрос в формате JSON).
            for line in p.open(encoding="utf-8"):
                # Пустые строки пропускаем.
                if not line.strip():
                    # К следующей строке.
                    continue
                # Разбираем JSON-строку.
                r = json.loads(line)
                # custom_id имеет вид «<номер пары>_<повтор>» — берём номер пары.
                idx = int(str(r["custom_id"]).split("_")[0])
                # Повторы одной пары не нужны — берём только первый запрос.
                if idx not in got:
                    # Текст последнего сообщения запроса — именно в нём код пары.
                    got[idx] = r["body"]["messages"][-1]["content"]
        # Если эта группа покрывает больше пар, чем лучшая до сих пор...
        if len(got) > len(best):
            # ...она становится лучшей.
            best = got
    # Возвращаем самую полную группу запросов.
    return best


# Вырезает два фрагмента кода из текста запроса prompt0.
def split_p0(content: str):
    # Запрос должен начинаться с «code1:\n{», иначе формат не тот.
    if not content.startswith(HEAD):
        # Сообщаем об ошибке (вызывающий код её поймает и пропустит пару).
        raise ValueError("неожиданное начало запроса prompt0")
    # Позиция границы между первым и вторым фрагментом (первое вхождение).
    i = content.index(MID)
    # Позиция текста после второго фрагмента (ищем с конца — последнее вхождение).
    j = content.rindex(TAIL0)
    # Первый фрагмент — между HEAD и MID, второй — между MID и TAIL0.
    return content[len(HEAD):i], content[i + len(MID):j]


# Восстанавливает шаблон промпта: заменяет код в настоящем запросе на метки <<CODE1>> и <<CODE2>>.
def extract_template(contents: dict, codes: dict):
    # Маленькая функция: собирает блок «code1:{a}\ncode2:{b}» так же, как он выглядит в запросах.
    block = lambda a, b: HEAD + a + MID + b + "}"
    # Перебираем запросы по номерам пар.
    for idx in sorted(contents):
        # Код пары, извлечённый ранее из prompt0 (или None, если его нет).
        c1, c2 = codes.get(idx, (None, None))
        # Пропускаем пары без кода и пары, где оба фрагмента одинаковы (тогда метки нельзя расставить однозначно).
        if c1 is None or c1 == c2:
            # К следующей паре.
            continue
        # Текст запроса для этой пары.
        text = contents[idx]
        # Блок с кодом этой пары.
        b = block(c1, c2)
        # Блок должен встречаться в запросе ровно один раз — иначе замена была бы неоднозначной.
        if text.count(b) == 1:
            # Шаблон: тот же запрос, но на месте кода — метки.
            tpl = text.replace(b, block("<<CODE1>>", "<<CODE2>>"))
            # Проверка: подставляем код первых 200 пар в шаблон и считаем, сколько раз получился ровно запрос авторов.
            ok = sum(1 for k in list(sorted(contents))[:200] if k in codes and
                     # Подстановка кода в шаблон и сравнение с оригинальным запросом.
                     tpl.replace("<<CODE1>>", codes[k][0], 1).replace("<<CODE2>>", codes[k][1], 1) == contents[k])
            # Возвращаем шаблон, число точных совпадений и сколько проверяли.
            return tpl, ok, min(200, len(contents))
    # Подходящей пары не нашлось — шаблона нет.
    return None, 0, 0


# Главная функция.
def main():
    # Разборщик параметров.
    ap = argparse.ArgumentParser()
    # --root — папка LLM4CCD из архива авторов.
    ap.add_argument("--root", type=Path, required=True, help="папка LLM4CCD")
    # --out — куда писать результаты (по умолчанию папка data).
    ap.add_argument("--out", type=Path, default=Path("data"))
    # Читаем параметры.
    a = ap.parse_args()
    # Создаём папку результатов, если её нет.
    a.out.mkdir(parents=True, exist_ok=True)
    # Папка с batch-файлами (тексты запросов авторов).
    bf = a.root / "batchFiles"
    # lexical_similarity — наша схожесть; similarity_bin — подпись диапазона схожести (например, «[0.5, 0.6)»).
    from llm_clone_judge.similarity import lexical_similarity, similarity_bin

    # Здесь сохраним код пар набора Java-random — по нему потом извлекаются шаблоны промптов.
    java_codes = None
    # Перебираем наборы: ds — имя у авторов, name — наше имя, lang — язык.
    for ds, (name, lang) in SETS.items():
        # Путь к файлу с описанием пар набора.
        tc_path = a.root / f"{ds}testCase.json"
        # Если файла нет (архив неполный) — пропускаем набор.
        if not tc_path.exists():
            # Сообщаем о пропуске.
            print(f"{ds}: нет {tc_path.name}, пропуск")
            # К следующему набору.
            continue
        # Список пар с метками ifClone и схожестью LCSSim.
        cases = json.loads(tc_path.read_text(encoding="utf-8"))
        # Тексты запросов prompt0 (в них есть код).
        contents = batch_contents(bf, ds, 0)
        # Словарь «номер пары -> (код1, код2)».
        codes = {}
        # Перебираем запросы.
        for idx, text in contents.items():
            # Пробуем вырезать код...
            try:
                # ...и сохраняем пару фрагментов.
                codes[idx] = split_p0(text)
            # Если формат запроса неожиданный...
            except ValueError:
                # ...просто пропускаем эту пару.
                pass
        # Счётчик записанных пар.
        n_ok = 0
        # Открываем выходной файл <out>/<имя>.jsonl на запись.
        with (a.out / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            # Перебираем пары набора с их номерами.
            for i, c in enumerate(cases):
                # Если кода для пары нет — пропускаем.
                if i not in codes:
                    # К следующей паре.
                    continue
                # Достаём два фрагмента кода.
                c1, c2 = codes[i]
                # Записываем одну строку JSON: номер, код, метка (клон или нет)...
                f.write(json.dumps({"id": str(i), "code1": c1, "code2": c2, "label": bool(int(c["ifClone"])),
                                    # ...язык, набор...
                                    "language": lang, "dataset": name,
                                    # ...и схожесть авторов; ensure_ascii=False — русские буквы пишем как есть.
                                    "similarity": float(c["LCSSim"])}, ensure_ascii=False) + "\n")
                # Ещё одна пара записана.
                n_ok += 1
        # проверка соответствия порядка: наша схожесть должна коррелировать с LCSSim авторов
        # Берём первые 150 пар, для которых есть код.
        sample = [i for i in range(len(cases)) if i in codes][:150]
        # Наша схожесть для этих пар (* раскладывает пару (код1, код2) на два аргумента).
        ours = [lexical_similarity(*codes[i], lang) for i in sample]
        # Схожесть авторов для тех же пар.
        theirs = [float(cases[i]["LCSSim"]) for i in sample]
        # Коэффициент корреляции (близко к 1 — значит, код сопоставлен с правильными парами). Нужно больше 2 точек.
        corr = statistics.correlation(ours, theirs) if len(sample) > 2 else float("nan")
        # Сколько пар в каждой ячейке «диапазон схожести × клон/не клон».
        bins = Counter((similarity_bin(float(c["LCSSim"])), bool(int(c["ifClone"]))) for c in cases)
        # Печатаем итог по набору: сколько пар с кодом, сколько клонов...
        print(f"{ds:16s} -> {a.out / (name + '.jsonl')}: {n_ok}/{len(cases)} пар с кодом; "
              # ...и корреляцию нашей схожести со схожестью авторов.
              f"клонов {sum(int(c['ifClone']) for c in cases)}; корреляция нашей схожести с LCSSim = {corr:.2f}")
        # Печатаем распределение пар по диапазонам.
        print("   диапазоны (диапазон, клон): " + ", ".join(f"{k}:{v}" for k, v in sorted(bins.items())))
        # Код набора Java-random запоминаем для извлечения шаблонов промптов.
        if ds == "Java-random":
            # Сохраняем словарь кода.
            java_codes = codes

    # Если набор Java-random был обработан — извлекаем шаблоны P0–P3.
    if java_codes:
        # Словарь «P0..P3 -> текст шаблона».
        tpls = {}
        # Перебираем наши промпты и соответствующие номера у авторов.
        for pid, num in AUTHOR_IDS.items():
            # Тексты запросов этого промпта на наборе Java-random.
            contents = batch_contents(bf, "Java-random", num)
            # Пытаемся восстановить шаблон.
            tpl, ok, total = extract_template(contents, java_codes)
            # Получилось...
            if tpl:
                # ...сохраняем шаблон...
                tpls[pid] = tpl
                # ...и сообщаем, на скольких запросах он точно воспроизводит оригинал.
                print(f"{pid} (prompt{num}): шаблон извлечён, точно воспроизводит {ok}/{total} запросов авторов")
            # Не получилось...
            else:
                # ...тогда программа будет использовать встроенный шаблон из prompts.py.
                print(f"{pid} (prompt{num}): шаблон извлечь не удалось, останется встроенный")
        # Записываем шаблоны в prompts_authors.json (indent=1 — с отступами, чтобы было удобно читать).
        (a.out / "prompts_authors.json").write_text(json.dumps(tpls, ensure_ascii=False, indent=1), encoding="utf-8")
        # Сообщаем, куда записали.
        print(f"шаблоны -> {a.out / 'prompts_authors.json'}")


# Срабатывает только при прямом запуске файла.
if __name__ == "__main__":
    # Запуск главной функции.
    main()
