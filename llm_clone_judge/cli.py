"""Консольный интерфейс.

Примеры:
  python -m llm_clone_judge sim a.java b.java
  python -m llm_clone_judge judge a.java b.java --model ollama:mistral:7b --prompt P2 --repeats 3
  python -m llm_clone_judge judge a.py b.py --lang python --two-stage --low 0 --high 0.6 --json
  python -m llm_clone_judge batch data/reference/input_small.json --out out.json --check data/reference/expected_small.json
"""
# ^ Описание модуля. CLI (command line interface) — это «пульт управления» проектом из командной строки.
#   Примеры выше:
#   1) sim   — посчитать только схожесть двух файлов с кодом;
#   2) judge — спросить модель Mistral (через Ollama), клоны ли это, промптом P2, 3 раза подряд;
#   3) judge с --two-stage — сначала счётчик схожести, модель только для сомнительных пар; --json — вывод в JSON;
#   4) batch — обработать целый файл пар и сверить результат с эталоном.
#   Есть ещё команда pareto (выбор лучшей конфигурации судьи) — она описана ниже в коде.

# Разрешает подсказки типов в старых версиях Python.
from __future__ import annotations

# argparse — стандартный модуль для разбора параметров командной строки (file1, --model и т. п.).
import argparse
# json — вывод результата в формате JSON (флаг --json).
import json
# sys — доступ к потоку ошибок (stderr) и к выходу из программы с кодом.
import sys
# Path — работа с путями к файлам: расширение, чтение текста.
from pathlib import Path

# LLMError — ошибка «модель не ответила»; make_client — создать клиента модели по строке.
from .connectors import LLMError, make_client
# LLM-судья для пары фрагментов.
from .judge import LLMJudge
# Схожесть пары и её диапазон.
from .similarity import lexical_similarity, similarity_bin
# Двухэтапный детектор: сначала схожесть, потом (если нужно) модель.
from .two_stage import TwoStageDetector

# Таблица «расширение файла -> язык». Например, .h считаем языком C, .hpp — C++.
EXT_LANG = {".java": "java", ".c": "c", ".h": "c", ".cpp": "cpp", ".cc": "cpp", ".hpp": "cpp", ".py": "python"}


# Определяет язык кода. Если язык задан явно (--lang) — берём его.
def _lang(path: str, explicit: str = None) -> str:
    # Иначе смотрим на расширение файла (в нижнем регистре); если расширение незнакомое — считаем, что это Java.
    return explicit or EXT_LANG.get(Path(path).suffix.lower(), "java")


# Главная функция CLI. argv — список параметров (None = взять из настоящей командной строки; тесты передают свой список).
# Возвращает код завершения: 0 — успех, 1 — проверка не пройдена, 2 — вердикт не получен, 3 — ошибка связи с моделью.
def main(argv=None) -> int:
    # Создаём разборщик параметров: имя программы и описание для справки (--help).
    ap = argparse.ArgumentParser(prog="llm_clone_judge", description="Судья на основе языковой модели для выявления клонов кода")
    # Разрешаем подкоманды (sim, judge, batch, pareto). Имя выбранной попадёт в поле cmd; без подкоманды — ошибка.
    sub = ap.add_subparsers(dest="cmd", required=True)

    # Подкоманда sim — только лексическая схожесть.
    s = sub.add_parser("sim", help="лексическая схожесть пары")
    s.add_argument("file1"); s.add_argument("file2"); s.add_argument("--lang")  # два файла с кодом и необязательный язык

    # Подкоманда judge — вердикт модели для одной пары.
    j = sub.add_parser("judge", help="вердикт судьи для пары фрагментов")
    j.add_argument("file1"); j.add_argument("file2"); j.add_argument("--lang")  # два файла с кодом и необязательный язык
    # Какую модель спрашивать; по умолчанию — Mistral 7B через Ollama.
    j.add_argument("--model", default="ollama:mistral:7b", help="ollama:<модель> | openai:<модель> | mock")
    # Вариант промпта (текста запроса): только P0, P1, P2 или P3; по умолчанию P2.
    j.add_argument("--prompt", default="P2", choices=["P0", "P1", "P2", "P3", "P4", "P5"])
    # Температура («случайность» ответов модели), дробное число; по умолчанию 0.3.
    j.add_argument("--temperature", type=float, default=0.3)
    # Сколько раз спросить модель (итог — по большинству голосов); по умолчанию 1.
    j.add_argument("--repeats", type=int, default=1)
    # Флаг (без значения): включить двухэтапную схему — сначала счётчик схожести.
    j.add_argument("--two-stage", action="store_true", help="сначала традиционный детектор")
    j.add_argument("--low", type=float, default=0.2); j.add_argument("--high", type=float, default=0.9)  # пороги схожести для --two-stage
    j.add_argument("--json", action="store_true"); j.add_argument("--show-responses", action="store_true")  # вывод в JSON; показать полные ответы модели

    # Подкоманда batch — обработка целого файла пар.
    b = sub.add_parser("batch", help="пакетная обработка файла пар (JSON/JSONL/CSV) с выводом в JSON")
    # Обязательный путь к входному файлу пар.
    b.add_argument("input", help="файл пар: .json, .jsonl или .csv (поля id, code1, code2, language, label)")
    # Обязательный параметр: куда записать результат.
    b.add_argument("--out", required=True, help="куда записать результат (JSON)")
    # Модель; по умолчанию "none" — работает только счётчик схожести, без модели.
    b.add_argument("--model", default="none", help="none (только детектор) | ollama:<модель> | openai:<модель> | mock")
    # Вариант промпта, как в judge.
    b.add_argument("--prompt", default="P2", choices=["P0", "P1", "P2", "P3", "P4", "P5"])
    # Температура; здесь по умолчанию 0.0 (ответы максимально предсказуемые).
    b.add_argument("--temperature", type=float, default=0.0)
    # Сколько раз спрашивать модель по одной паре.
    b.add_argument("--repeats", type=int, default=1)
    b.add_argument("--low", type=float, default=0.0); b.add_argument("--high", type=float, default=0.6)  # пороги схожести (как в экспериментах: 0 и 0.6)
    # Необязательный путь к эталонному результату для сверки.
    b.add_argument("--check", help="эталонный выход (JSON) для сравнения")

    # Подкоманда pareto — выбор лучшей настройки судьи по нескольким критериям (связь с лабораторными по МПР).
    pp = sub.add_parser("pareto", help="множество Парето и выбор конфигурации судьи (XML DecisionModel или JSON)")
    # Обязательный путь к файлу модели выбора (XML или JSON).
    pp.add_argument("input", help="модель выбора: .xml (DecisionModel) или .json")
    # Обязательный параметр: куда записать результат.
    pp.add_argument("--out", required=True, help="куда записать результат (JSON)")
    # Ограничение на критерий, например cons5>=0.9; action="append" — можно указать несколько раз, они соберутся в список.
    pp.add_argument("--constraint", action="append", help="ограничение вида cons5>=0.9 (можно несколько)")
    # Порядок важности критериев через запятую — по нему выбирается одна конфигурация из множества Парето.
    pp.add_argument("--order", help="порядок критериев для выбора на множестве Парето, через запятую")
    # Необязательный путь к эталону для сверки.
    pp.add_argument("--check", help="эталонный выход (JSON) для сравнения")

    # Разбираем параметры командной строки; результат — объект a с полями (a.cmd, a.file1, a.model ...).
    a = ap.parse_args(argv)
    # Если выбрана подкоманда pareto —
    if a.cmd == "pareto":
        # подгружаем её модуль только сейчас (чтобы другие команды не тратили на это время)
        from .pareto import pareto_main
        # и передаём ей управление; её код завершения возвращаем наружу.
        return pareto_main(a)
    if a.cmd == "batch":  # пакетный режим читает файл пар, а не два файла с кодом
        # Подгружаем модуль пакетной обработки.
        from .batch import batch_main
        # Пробуем выполнить пакетную обработку.
        try:
            # Возвращаем её код завершения (0 — успех, 1 — не совпало с эталоном).
            return batch_main(a)
        # Если модель не ответила —
        except LLMError as e:
            # печатаем сообщение в поток ошибок (stderr), а не в обычный вывод,
            print(f"Ошибка обращения к модели: {e}", file=sys.stderr)
            # и возвращаем код 3 («ошибка связи с моделью»).
            return 3
    # Остались команды sim и judge: обеим нужны два файла с кодом. Читаем первый...
    code1 = Path(a.file1).read_text(encoding="utf-8")
    # ...и второй.
    code2 = Path(a.file2).read_text(encoding="utf-8")
    # Язык определяем по первому файлу (или берём из --lang).
    lang = _lang(a.file1, a.lang)

    # Команда sim:
    if a.cmd == "sim":
        # считаем схожесть
        v = lexical_similarity(code1, code2, lang)
        # и печатаем её с 4 знаками после запятой, затем через табуляцию — диапазон схожести.
        print(f"{v:.4f}\t{similarity_bin(v)}")
        # Успех.
        return 0

    # Дальше — команда judge. Обращение к модели может упасть, поэтому оборачиваем в try.
    try:
        # Создаём клиента модели и судью с выбранными промптом, температурой и числом повторов.
        judge = LLMJudge(make_client(a.model), a.prompt, a.temperature, a.repeats)
        # Если указан --two-stage — решает двухэтапный детектор (схожесть, потом модель);
        # обратная косая черта «\» в конце строки значит «продолжение на следующей строке».
        v = TwoStageDetector(judge, a.low, a.high).detect(code1, code2, lang) if a.two_stage \
            else judge.judge(code1, code2, lang)  # ...иначе модель спрашивается сразу
    # Если модель не ответила —
    except LLMError as e:
        # печатаем ошибку и подсказку: запущена ли Ollama, скачана ли модель, задан ли ключ OpenAI
        # (три строки склеиваются в одно сообщение; вывод — в поток ошибок).
        print(f"Ошибка обращения к модели: {e}\n"
              "Проверьте, что Ollama запущена (ollama serve) и модель загружена (ollama pull <модель>),\n"
              "либо что задан OPENAI_API_KEY.", file=sys.stderr)
        # Код 3 — «ошибка связи с моделью».
        return 3
    # Если просили вывод в JSON —
    if a.json:
        # превращаем вердикт в словарь.
        d = v.to_dict()
        # Если полные ответы модели показывать не просили —
        if not a.show_responses:
            # убираем их из словаря (они длинные).
            d.pop("responses")
        # Печатаем словарь как JSON с отступами и русскими буквами.
        print(json.dumps(d, ensure_ascii=False, indent=2))
    # Иначе — обычный текстовый вывод.
    else:
        # Итоговый вердикт («клон» / «не клон» / «не определено»).
        print(f"Вердикт: {v.label}")
        # Лексическая схожесть (3 знака после запятой) и её диапазон.
        print(f"Лексическая схожесть: {v.lexical_similarity:.3f} {similarity_bin(v.lexical_similarity)}")
        # Если модель дала свою оценку схожести (так бывает с промптом P2) —
        if v.llm_similarity is not None:
            # печатаем её.
            print(f"Оценка схожести моделью: {v.llm_similarity:.2f}")
        # Насколько повторные ответы модели согласны между собой, плюс имя модели, промпт и время в секундах.
        print(f"Согласие голосов: {v.agreement:.2f}  ({v.model}, {v.prompt_id}, {v.latency_s:.1f} с)")
        # Краткое объяснение решения от модели.
        print(f"Обоснование: {v.rationale}")
        # Если просили показать полные ответы —
        if a.show_responses:
            # перебираем их с нумерацией с единицы
            for i, r in enumerate(v.responses, 1):
                # и печатаем каждый под заголовком «--- ответ N ---».
                print(f"--- ответ {i} ---\n{r}")
    # Код 0, если вердикт получен; код 2, если модель так и не дала понятного ответа (вердикт None).
    return 0 if v.is_clone is not None else 2


# Этот блок срабатывает, только если файл запущен напрямую (а не импортирован другим модулем).
if __name__ == "__main__":
    # Запускаем main() и завершаем программу с её кодом возврата.
    sys.exit(main())
