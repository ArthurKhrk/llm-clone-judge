"""Иллюстративный пример отчёта (раздел 1): каждый шаг алгоритма на трёх парах коротких функций.

A — сумма элементов циклом; B — то же с другими именами (клон типа 2);
C — сумма через sum() (клон типа 4); D — произведение (не клон, но каркас тот же).
Числа в утверждениях совпадают с таблицами 1.1–1.5 отчёта.
"""
from pathlib import Path

import pytest

from llm_clone_judge.connectors import MockClient
from llm_clone_judge.datasets import load_pairs
from llm_clone_judge.discriminator import parse_verdict
from llm_clone_judge.judge import LLMJudge, aggregate
from llm_clone_judge.metrics import confusion
from llm_clone_judge.normalize import normalize_tokens, tokenize
from llm_clone_judge.prompts import build_prompt
from llm_clone_judge.similarity import levenshtein, levenshtein_matrix, lexical_similarity
from llm_clone_judge.two_stage import TwoStageDetector, route

DIR = Path(__file__).resolve().parent.parent / "data" / "illustrative"
A, B, C, D = ((DIR / f"{n}.py").read_text(encoding="utf-8") for n in "ABCD")


def norm(code):
    return normalize_tokens(code, "python")


# --- Шаг 1. Токенизация и нормализация ------------------------------------------------------
def test_step1_tokens_of_A():
    assert tokenize(A, "python") == ["def", "total", "(", "xs", ")", ":", "s", "=", "0",
                                     "for", "x", "in", "xs", ":", "s", "+=", "x", "return", "s"]


def test_step1_normalization_hides_names_but_keeps_keywords_and_literals():
    assert " ".join(norm(A)) == "def ID ( ID ) : ID = 0 for ID in ID : ID += ID return ID"
    assert norm(B) == norm(A)                       # переименование не видно после нормализации
    assert " ".join(norm(C)) == "def ID ( ID ) : return ID ( ID )"
    assert " ".join(norm(D)) == "def ID ( ID ) : ID = 1 for ID in ID : ID *= ID return ID"
    assert [len(norm(x)) for x in (A, B, C, D)] == [19, 19, 11, 19]


# --- Шаг 2. Расстояние Левенштейна: матрица динамического программирования --------------------
def test_step2_dp_matrix_on_two_statements():
    a = norm("x = x + 1")          # ID = ID + 1
    b = norm("y += 1")             # ID += 1
    assert levenshtein_matrix(a, b) == [[0, 1, 2, 3],
                                        [1, 0, 1, 2],
                                        [2, 1, 1, 2],
                                        [3, 2, 2, 2],
                                        [4, 3, 3, 3],
                                        [5, 4, 4, 3]]


def test_step2_dp_matrix_A_vs_C():
    d = levenshtein_matrix(norm(A), norm(C))
    assert len(d) == 20 and len(d[0]) == 12
    assert d[6][6] == 0                              # общий заголовок «def ID ( ID ) :» — 6 совпадений
    assert d[19][11] == 11 == levenshtein(norm(A), norm(C))


def test_step2_distances():
    assert levenshtein(norm(A), norm(B)) == 0
    assert levenshtein(norm(A), norm(D)) == 2      # 0 -> 1 и += -> *=


# --- Шаг 3. Схожесть sim ------------------------------------------------------------------------
@pytest.mark.parametrize("other, expected", [(B, 1.0), (C, 8 / 19), (D, 17 / 19)])
def test_step3_similarity(other, expected):
    assert lexical_similarity(A, other, "python") == pytest.approx(expected)


# --- Шаг 4. Первый этап: маршрут пары при порогах (0; 0,6) ---------------------------------
def test_step4_routes():
    assert route(1.0, 0.0, 0.6).stage == "lexical-clone"         # A–B: клон без вызова модели
    assert route(8 / 19, 0.0, 0.6).stage == "llm"                # A–C: решает модель
    assert route(17 / 19, 0.0, 0.6).stage == "lexical-clone"     # A–D: ошибка детектора!
    assert route(17 / 19, 0.0, 0.9).stage == "llm"               # при пороге 0,9 A–D ушла бы в модель


# --- Шаг 5. Запрос к модели (промпт P2) -----------------------------------------------------------
def test_step5_prompt_contains_both_fragments_in_authors_format():
    p = build_prompt("P2", A, C, "python")
    assert p.startswith("Please analyze the following two code snippets")
    assert "code1:\n{" + A + "}\ncode2:\n{" + C + "}" in p


# --- Шаг 6. Дискриминатор: текст ответа -> голос --------------------------------------------
@pytest.mark.parametrize("text, vote", [
    ("Yes", True),
    ("no.", False),
    ("Similarity score: 8/10. Type-4 clone.\nResult: yes", True),
    ("Both functions return the sum of the list.\nYes", True),
    ("Yes, the logic is the same.\nNo, the code differs.", None),   # противоречие
    ("The snippets use different constructs.", None),               # нет ответа
])
def test_step6_discriminator(text, vote):
    assert parse_verdict(text) is vote


# --- Шаг 7. Голосование по n = 3 ответам -------------------------------------------------------
def test_step7_voting():
    assert aggregate([True, None, True]) == (True, 1.0)     # u = 2, z = 0
    assert aggregate([True, False, None]) == (False, 0.5)   # ничья -> «не клон»
    assert aggregate([None, None, None]) == (None, 0.0)     # отказ от решения


# --- Шаги 1–7 вместе: двухэтапный судья на трёх парах --------------------------------------
def test_pipeline_on_three_pairs():
    model = MockClient(script=["Yes",
                               "The snippets use different constructs.",
                               "Both functions return the sum of the list.\nYes"])
    det = TwoStageDetector(LLMJudge(model, "P2", 0.3, n_repeats=3), low=0.0, high=0.6)
    v_ab, v_ac, v_ad = (det.detect(A, x, "python") for x in (B, C, D))
    assert (v_ab.is_clone, v_ab.source) == (True, "lexical")
    assert (v_ac.is_clone, v_ac.votes, v_ac.agreement) == (True, [True, None, True], 1.0)
    assert (v_ad.is_clone, v_ad.source) == (True, "lexical")
    assert len(model.calls) == 3 and det.llm_calls == 3     # модель вызвана только для A–C


# --- Шаг 8. Метрики качества на трёх парах ------------------------------------------------------
def test_step8_metrics():
    sc = confusion([True, True, False], [True, True, True])
    assert (sc.tp, sc.fp, sc.tn, sc.fn) == (2, 1, 0, 0)
    assert sc.precision == pytest.approx(2 / 3)
    assert sc.recall == 1.0
    assert sc.f1 == pytest.approx(0.8)


def test_pairs_file_matches_code_files():
    pairs = load_pairs(str(DIR / "pairs.json"))
    assert [p.id for p in pairs] == ["A-B", "A-C", "A-D"]
    assert [p.label for p in pairs] == [True, True, False]
    assert pairs[1].code2 == C
