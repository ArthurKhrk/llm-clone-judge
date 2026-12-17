"""Иллюстративный пример отчёта (раздел 1): каждый шаг алгоритма на трёх парах коротких функций.

A — сумма элементов циклом; B — то же с другими именами (клон типа 2);
C — сумма через sum() (клон типа 4); D — произведение (не клон, но каркас тот же).
Числа в утверждениях совпадают с таблицами 1.1–1.5 отчёта.
"""
# ^ Описание файла: эти тесты — «живая» версия иллюстративного примера из отчёта.
#   Если какой-то тест упадёт, значит числа в таблицах 1.1–1.5 отчёта больше не соответствуют коду.

# Path — удобная работа с путями к файлам (склеивание папок через «/»).
from pathlib import Path

# pytest — программа, которая находит функции test_* и запускает их; отсюда же approx и parametrize.
import pytest

# MockClient — «поддельная» модель: вместо настоящей LLM отвечает заранее заданными текстами.
from llm_clone_judge.connectors import MockClient
# load_pairs — читает файл с парами кода (JSON/JSONL/CSV) в список объектов CodePair.
from llm_clone_judge.datasets import load_pairs
# parse_verdict — дискриминатор: превращает текст ответа модели в True («да»), False («нет») или None («не понял»).
from llm_clone_judge.discriminator import parse_verdict
# LLMJudge — сам судья; aggregate — подсчёт голосов по нескольким ответам модели.
from llm_clone_judge.judge import LLMJudge, aggregate
# confusion — считает TP/FP/TN/FN и по ним precision, recall, F1.
from llm_clone_judge.metrics import confusion
# tokenize — разбивает код на токены; normalize_tokens — ещё и заменяет имена на «ID».
from llm_clone_judge.normalize import normalize_tokens, tokenize
# build_prompt — собирает текст запроса к модели по шаблону P0–P3.
from llm_clone_judge.prompts import build_prompt
# Функции расстояния Левенштейна, полной матрицы расстояний и итоговой лексической схожести sim.
from llm_clone_judge.similarity import levenshtein, levenshtein_matrix, lexical_similarity
# TwoStageDetector — двухэтапная схема; route — решает, куда отправить пару по значению sim.
from llm_clone_judge.two_stage import TwoStageDetector, route

# Папка с примерами: от этого файла (tests/test_illustrative.py) поднимаемся на 2 уровня вверх -> data/illustrative.
DIR = Path(__file__).resolve().parent.parent / "data" / "illustrative"
# Читаем четыре файла A.py, B.py, C.py, D.py и кладём их текст в переменные A, B, C, D.
A, B, C, D = ((DIR / f"{n}.py").read_text(encoding="utf-8") for n in "ABCD")


# Короткая вспомогательная функция, чтобы не писать каждый раз normalize_tokens(..., "python").
def norm(code):
    # Возвращает список нормализованных токенов кода на Python (имена заменены на «ID»).
    return normalize_tokens(code, "python")


# --- Шаг 1. Токенизация и нормализация ------------------------------------------------------
# Проверяет шаг 1 алгоритма (таблица 1.1 отчёта): код A правильно режется на 19 токенов,
# комментарии и пробелы пропадают, а имена (total, xs, s, x) пока остаются как есть.
def test_step1_tokens_of_A():
    # Ожидаемый список токенов функции A: def total(xs): s = 0; for x in xs: s += x; return s.
    assert tokenize(A, "python") == ["def", "total", "(", "xs", ")", ":", "s", "=", "0",
                                     # продолжение списка: тело цикла и return — всего 19 токенов
                                     "for", "x", "in", "xs", ":", "s", "+=", "x", "return", "s"]


# Проверяет нормализацию (таблица 1.2): все имена становятся «ID», а ключевые слова (def, for,
# return) и числа (0, 1) остаются. Поэтому переименование (клон типа 2) становится незаметным.
def test_step1_normalization_hides_names_but_keeps_keywords_and_literals():
    # Нормализованный A: имена заменены на ID, число 0 и ключевые слова сохранены.
    assert " ".join(norm(A)) == "def ID ( ID ) : ID = 0 for ID in ID : ID += ID return ID"
    assert norm(B) == norm(A)                       # переименование не видно после нормализации
    # C (через sum()) короче: «sum» — это тоже имя, поэтому оно стало ID.
    assert " ".join(norm(C)) == "def ID ( ID ) : return ID ( ID )"
    # D отличается от A только двумя токенами: 1 вместо 0 и *= вместо +=.
    assert " ".join(norm(D)) == "def ID ( ID ) : ID = 1 for ID in ID : ID *= ID return ID"
    # Длины последовательностей: A, B, D — по 19 токенов, C — 11. Эти числа идут в формулу sim.
    assert [len(norm(x)) for x in (A, B, C, D)] == [19, 19, 11, 19]


# --- Шаг 2. Расстояние Левенштейна: матрица динамического программирования --------------------
# Проверяет, что матрица Левенштейна заполняется по правилу
# d[i][j] = min(сверху+1, слева+1, диагональ + (0, если токены равны, иначе 1)) — на маленьком примере из отчёта.
def test_step2_dp_matrix_on_two_statements():
    a = norm("x = x + 1")          # ID = ID + 1
    b = norm("y += 1")             # ID += 1
    # Матрица 6×4: строк = 5 токенов a + 1, столбцов = 3 токена b + 1. Первая строка/столбец — 0,1,2,...
    assert levenshtein_matrix(a, b) == [[0, 1, 2, 3],
                                        # строка «ID»: совпадает с первым токеном b -> 0 в диагонали
                                        [1, 0, 1, 2],
                                        # строка «=»: не равен ни одному токену b
                                        [2, 1, 1, 2],
                                        # строка «ID»
                                        [3, 2, 2, 2],
                                        # строка «+»
                                        [4, 3, 3, 3],
                                        # строка «1»: правый нижний угол = 3 — это и есть расстояние
                                        [5, 4, 4, 3]]


# Проверяет матрицу для пары A–C (таблица 1.3): её размер, совпадение общего заголовка
# и итоговое расстояние 11 (оно же получается экономной функцией levenshtein).
def test_step2_dp_matrix_A_vs_C():
    # Строим полную матрицу для нормализованных A (19 токенов) и C (11 токенов).
    d = levenshtein_matrix(norm(A), norm(C))
    # Размер: 19+1 = 20 строк и 11+1 = 12 столбцов (лишняя строка/столбец — «пустое начало»).
    assert len(d) == 20 and len(d[0]) == 12
    assert d[6][6] == 0                              # общий заголовок «def ID ( ID ) :» — 6 совпадений
    # Правый нижний угол = 11 правок; полная матрица и экономная функция дают одно и то же число.
    assert d[19][11] == 11 == levenshtein(norm(A), norm(C))


# Проверяет расстояния для двух других пар: A–B (0 правок — после нормализации одинаковы)
# и A–D (2 замены). Эти числа используются в таблице 1.3.
def test_step2_distances():
    # A и B после нормализации совпадают полностью — править нечего.
    assert levenshtein(norm(A), norm(B)) == 0
    assert levenshtein(norm(A), norm(D)) == 2      # 0 -> 1 и += -> *=


# --- Шаг 3. Схожесть sim ------------------------------------------------------------------------
# Проверяет формулу sim = (max(|A|,|B|) - LevTS) / max(|A|,|B|) (таблица 1.4):
#   A–B: (19-0)/19 = 1;  A–C: (19-11)/19 = 8/19 ≈ 0,42;  A–D: (19-2)/19 = 17/19 ≈ 0,89.
# parametrize запускает этот тест 3 раза — по разу для каждой пары (other, expected).
@pytest.mark.parametrize("other, expected", [(B, 1.0), (C, 8 / 19), (D, 17 / 19)])
def test_step3_similarity(other, expected):
    # approx — сравнение дробных чисел с маленьким допуском (дроби в компьютере неточны).
    assert lexical_similarity(A, other, "python") == pytest.approx(expected)


# --- Шаг 4. Первый этап: маршрут пары при порогах (0; 0,6) ---------------------------------
# Проверяет правило первого этапа: sim >= high -> «клон» без модели; sim < low -> «не клон»;
# иначе пара отправляется LLM. Здесь low = 0, high = 0,6 (как в отчёте).
def test_step4_routes():
    assert route(1.0, 0.0, 0.6).stage == "lexical-clone"         # A–B: клон без вызова модели
    assert route(8 / 19, 0.0, 0.6).stage == "llm"                # A–C: решает модель
    assert route(17 / 19, 0.0, 0.6).stage == "lexical-clone"     # A–D: ошибка детектора!
    assert route(17 / 19, 0.0, 0.9).stage == "llm"               # при пороге 0,9 A–D ушла бы в модель


# --- Шаг 5. Запрос к модели (промпт P2) -----------------------------------------------------------
# Проверяет, что промпт P2 начинается с текста авторов статьи и содержит оба фрагмента кода
# ровно в формате авторов: «code1:\n{код}\ncode2:\n{код}».
def test_step5_prompt_contains_both_fragments_in_authors_format():
    # Собираем запрос P2 для пары A–C.
    p = build_prompt("P2", A, C, "python")
    # Начало запроса — дословная инструкция из статьи (Dou et al., prompt4).
    assert p.startswith("Please analyze the following two code snippets")
    # Код A и код C вставлены в фигурные скобки после меток code1 и code2.
    assert "code1:\n{" + A + "}\ncode2:\n{" + C + "}" in p


# --- Шаг 6. Дискриминатор: текст ответа -> голос --------------------------------------------
# Проверяет правила дискриминатора (таблица 1.5): короткий «да/нет» распознаётся; если в ответе
# есть рассуждение — берётся итоговая строка; противоречивый ответ или ответ без «да/нет» -> None.
# parametrize запускает тест 6 раз — по одному на каждую пару (текст ответа, ожидаемый голос).
@pytest.mark.parametrize("text, vote", [
    # Простое «Yes» -> голос «клон».
    ("Yes", True),
    # «no.» с маленькой буквы и точкой -> всё равно «не клон».
    ("no.", False),
    # Оценка и тип клона, а в конце «Result: yes» -> «клон».
    ("Similarity score: 8/10. Type-4 clone.\nResult: yes", True),
    # Объяснение, затем отдельной строкой «Yes» -> «клон».
    ("Both functions return the sum of the list.\nYes", True),
    ("Yes, the logic is the same.\nNo, the code differs.", None),   # противоречие
    ("The snippets use different constructs.", None),               # нет ответа
])  # конец списка случаев
def test_step6_discriminator(text, vote):
    # «is», а не «==»: так None не спутается с False (оба «ложные», но это разные ответы).
    assert parse_verdict(text) is vote


# --- Шаг 7. Голосование по n = 3 ответам -------------------------------------------------------
# Проверяет правило голосования: побеждает большинство среди распознанных голосов (None не считается);
# при ничьей — «не клон»; если ничего не распознано — отказ от решения (None).
# Второе число — доля голосов за итоговое решение (согласие), u — голоса «да», z — голоса «нет».
def test_step7_voting():
    assert aggregate([True, None, True]) == (True, 1.0)     # u = 2, z = 0
    assert aggregate([True, False, None]) == (False, 0.5)   # ничья -> «не клон»
    assert aggregate([None, None, None]) == (None, 0.0)     # отказ от решения


# --- Шаги 1–7 вместе: двухэтапный судья на трёх парах --------------------------------------
# Проверяет всю цепочку сразу: A–B и A–D решает лексический детектор (sim >= 0,6), а модель
# вызывается только для A–C — ровно 3 раза (n = 3). Так подтверждается экономия вызовов LLM.
def test_pipeline_on_three_pairs():
    # Поддельная модель выдаст по очереди три заготовленных ответа (на 3 повтора для пары A–C).
    model = MockClient(script=["Yes",
                               # второй ответ без «да/нет» -> дискриминатор вернёт None
                               "The snippets use different constructs.",
                               # третий ответ: объяснение + «Yes» -> True
                               "Both functions return the sum of the list.\nYes"])
    # Судья: промпт P2, температура 0,3, 3 повтора; пороги первого этапа low = 0, high = 0,6.
    det = TwoStageDetector(LLMJudge(model, "P2", 0.3, n_repeats=3), low=0.0, high=0.6)
    # Прогоняем три пары: A с B, A с C, A с D; результаты кладём в три переменные.
    v_ab, v_ac, v_ad = (det.detect(A, x, "python") for x in (B, C, D))
    # A–B: sim = 1 -> клон, решил лексический детектор (модель не нужна).
    assert (v_ab.is_clone, v_ab.source) == (True, "lexical")
    # A–C: голоса [да, ?, да] -> клон, согласие 1,0 (оба распознанных голоса — «да»).
    assert (v_ac.is_clone, v_ac.votes, v_ac.agreement) == (True, [True, None, True], 1.0)
    # A–D: sim ≈ 0,89 -> детектор ошибочно считает клоном (реально это произведение, а не сумма).
    assert (v_ad.is_clone, v_ad.source) == (True, "lexical")
    assert len(model.calls) == 3 and det.llm_calls == 3     # модель вызвана только для A–C


# --- Шаг 8. Метрики качества на трёх парах ------------------------------------------------------
# Проверяет формулы метрик: precision = TP/(TP+FP), recall = TP/(TP+FN), F1 = 2PR/(P+R).
# Правильные ответы: A–B клон, A–C клон, A–D не клон; судья сказал «клон» на все три.
def test_step8_metrics():
    # Первый список — правильные ответы (разметка), второй — ответы судьи.
    sc = confusion([True, True, False], [True, True, True])
    # 2 верных «клона» (TP), 1 ложная тревога на A–D (FP), верных «не клонов» и пропусков нет.
    assert (sc.tp, sc.fp, sc.tn, sc.fn) == (2, 1, 0, 0)
    # Точность = 2 / (2 + 1) = 2/3.
    assert sc.precision == pytest.approx(2 / 3)
    # Полнота = 2 / (2 + 0) = 1: ни один настоящий клон не пропущен.
    assert sc.recall == 1.0
    # F1 = 2 · (2/3) · 1 / (2/3 + 1) = 0,8.
    assert sc.f1 == pytest.approx(0.8)


# Проверяет, что файл pairs.json (вход для пакетного режима) описывает те же пары, что и файлы A–D:
# правильные id, правильная разметка (A–D — не клон) и тот же самый код.
def test_pairs_file_matches_code_files():
    # Загружаем пары из data/illustrative/pairs.json.
    pairs = load_pairs(str(DIR / "pairs.json"))
    # Порядок и названия пар.
    assert [p.id for p in pairs] == ["A-B", "A-C", "A-D"]
    # Разметка: A–B и A–C — клоны, A–D — не клон.
    assert [p.label for p in pairs] == [True, True, False]
    # Второй фрагмент пары A–C в JSON совпадает с текстом файла C.py.
    assert pairs[1].code2 == C
