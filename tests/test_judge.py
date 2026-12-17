"""Модульные тесты прототипа LLM-судьи.

Три примера из задания (data/examples):
  ex1_codenet — пример в духе CN-random: два принятых решения одной задачи (клон по разметке CodeNet);
  ex2_type2   — Type-2: переименованные идентификаторы;
  ex3_type4   — Type-4: одна задача, разные алгоритмы (Кадане O(n) и перебор O(n^2)).
Тесты не требуют LLM: модель заменена заглушкой MockClient. Живой тест с Ollama
запускается, только если задана переменная окружения OLLAMA_MODEL.
"""
import json
import os
from pathlib import Path

import pytest

from llm_clone_judge import LLMJudge, MockClient, TwoStageDetector, lexical_similarity, parse_verdict
from llm_clone_judge.datasets import CodePair, stratified_sample
from llm_clone_judge.discriminator import parse_answer
from llm_clone_judge.judge import aggregate
from llm_clone_judge.metrics import confusion, consistency_curve, f1_range_over_repeats
from llm_clone_judge.normalize import normalize_tokens, tokenize
from llm_clone_judge.prompts import PROMPTS, build_prompt
from llm_clone_judge.runner import ResponseLog, query_all
from llm_clone_judge.similarity import levenshtein, similarity_bin, token_ratio
from llm_clone_judge.two_stage import route, simulate_offline

EX = Path(__file__).resolve().parents[1] / "data" / "examples"


def load(ex, ext):
    return (EX / ex / f"a.{ext}").read_text(encoding="utf-8"), (EX / ex / f"b.{ext}").read_text(encoding="utf-8")


# ---------- нормализация и схожесть ----------

def test_comments_removed_and_ids_normalized():
    toks = normalize_tokens("int x = 1; // comment\n/* block */ y = x + 2;", "java")
    assert toks == ["int", "ID", "=", "1", ";", "ID", "=", "ID", "+", "2", ";"]


def test_python_tokenizer_keeps_keywords():
    toks = normalize_tokens("def f(a):\n    return a  # c", "python")
    assert toks == ["def", "ID", "(", "ID", ")", ":", "return", "ID"]


def test_levenshtein_basic():
    assert levenshtein(list("kitten"), list("sitting")) == 3
    assert token_ratio([], []) == 1.0
    assert token_ratio(["a", "b"], ["a", "c"]) == 0.5


def test_bins():
    assert similarity_bin(1.0) == "[1.0]"
    assert similarity_bin(0.95) == "[0.8,1.0)"
    assert similarity_bin(0.0) == "[0.0,0.2)"
    assert similarity_bin(0.4) == "[0.4,0.6)"


def test_example_type2_is_identical_after_normalization():
    a, b = load("ex2_type2", "java")
    assert tokenize(a) != tokenize(b)  # исходные токены различаются
    assert lexical_similarity(a, b, "java") == pytest.approx(1.0)


def test_example_type4_has_low_lexical_similarity():
    a, b = load("ex3_type4", "py")
    s = lexical_similarity(a, b, "python")
    assert s < 0.6  # традиционный лексический детектор этот клон не находит


def test_example_codenet_is_ambiguous():
    a, b = load("ex1_codenet", "java")
    s = lexical_similarity(a, b, "java")
    assert 0.3 < s < 0.8  # попадает в «серую зону» — именно для неё нужен LLM-судья


# ---------- промпты ----------

def test_prompt_p0_exact_and_contains_code():
    a, b = load("ex2_type2", "java")
    p = build_prompt("P0", a, b, "java")
    assert PROMPTS["P0"].exact
    assert p.endswith("answer with yes or no and no explanation.")
    assert p.startswith("code1:\n{" + a + "}\ncode2:\n{" + b + "}")
    assert "bubbleSort" in p and "sortValues" in p
    assert p.index("code1:") < p.index("code2:")


@pytest.mark.parametrize("pid", ["P1", "P2", "P3"])
def test_cot_prompts_put_code_after_instruction(pid):
    p = build_prompt(pid, "A();", "B();")
    assert p.lower().index("only output") < p.index("code1:\n{A();}")
    assert p.endswith("code2:\n{B();}\n")


def test_unknown_prompt():
    with pytest.raises(ValueError):
        build_prompt("P9", "a", "b")


# ---------- дискриминатор ----------

@pytest.mark.parametrize("text,expected", [
    ("Yes", True), ("No.", False), ("yes, they solve the same problem", True),
    ("**Result: No**", False), ("Reasoning ...\nBoth sort arrays.\nResult: yes", True),
    ("Answer: NO", False), ("", None), ("Maybe", None),
    ("Yes.\n...\nResult: no", None),  # противоречие -> не распознано
    ("I think they are probably similar but it depends", None),
])
def test_discriminator(text, expected):
    assert parse_verdict(text) is expected


def test_parse_answer_extracts_score_and_type():
    pa = parse_answer("Similarity score: 8/10\nClone type: Type-3\nBoth compute sums.\nResult: yes")
    assert pa.verdict is True and pa.llm_score == pytest.approx(0.8) and pa.clone_type == "Type-3"
    assert "compute sums" in pa.rationale


# ---------- агрегирование и судья ----------

def test_aggregate_majority_and_ties():
    assert aggregate([True, True, False]) == (True, pytest.approx(2 / 3))
    assert aggregate([True, False], tie_break=False)[0] is False
    assert aggregate([None, None])[0] is None
    assert aggregate([None, True])[0] is True


@pytest.mark.parametrize("ex,ext,lang,answers,expected", [
    ("ex1_codenet", "java", "java", ["Yes"], True),
    ("ex2_type2", "java", "java", ["Result: yes"], True),
    ("ex3_type4", "py", "python", ["Both find the maximum subarray sum.\nResult: yes", "Result: yes", "Result: no"], True),
])
def test_judge_on_examples(ex, ext, lang, answers, expected):
    a, b = load(ex, ext)
    client = MockClient(script=answers)
    v = LLMJudge(client, "P2", 0.3, n_repeats=len(answers)).judge(a, b, lang)
    assert v.is_clone is expected
    assert len(client.calls) == len(answers)
    assert "code1:\n{" in client.calls[0] and "code2:\n{" in client.calls[0]
    assert "Лексическая схожесть" in v.rationale
    assert 0.0 <= v.lexical_similarity <= 1.0


def test_judge_unrecognized_answer():
    v = LLMJudge(MockClient(script=["It depends on the context."]), "P0").judge("int a;", "int b;")
    assert v.is_clone is None and v.label == "не определено"


# ---------- двухэтапная схема ----------

def test_route():
    assert route(0.95, 0.2, 0.9).stage == "lexical-clone"
    assert route(0.1, 0.2, 0.9).stage == "lexical-nonclone"
    assert route(0.5, 0.2, 0.9).decision is None


def test_two_stage_skips_llm_for_type2_and_calls_it_for_type4():
    client = MockClient(script=["Result: yes"])
    det = TwoStageDetector(LLMJudge(client, "P2"), low=0.2, high=0.9)
    a, b = load("ex2_type2", "java")
    v = det.detect(a, b, "java")
    assert v.is_clone and v.source == "lexical" and not client.calls
    a, b = load("ex3_type4", "py")
    v = det.detect(a, b, "python")
    assert v.is_clone and v.source == "llm" and len(client.calls) == 1 and det.llm_calls == 1


def test_simulate_offline_counts():
    sims = [1.0, 0.95, 0.5, 0.4, 0.1]
    y = [True, True, True, False, False]
    llm = [True, True, True, False, True]
    res = simulate_offline(sims, y, llm, [1.0] * 5, low=0.2, high=0.9)
    assert res["llm_share"] == 0.4 and res["calls_saved"] == 0.6
    assert res["f1"] == 1.0  # LLM ошибся на паре 0.1, но её отсёк детектор


# ---------- метрики ----------

def test_confusion_and_f1():
    s = confusion([True, True, False, False], [True, None, True, False], unknown_as=False)
    assert (s.tp, s.fn, s.fp, s.tn, s.unknown) == (1, 1, 1, 1, 1)
    assert s.f1 == pytest.approx(0.5)
    s = confusion([True, True, False, False], [True, None, True, False])  # как у авторов: исключить
    assert (s.tp, s.fn, s.fp, s.tn, s.unknown) == (1, 0, 1, 1, 1)
    assert s.f1 == pytest.approx(2 / 3)


def test_consistency():
    runs = [[True] * 5, [True, True, False, True, True], [False] * 5, [None, None, None, None, None]]
    c = consistency_curve(runs, 5)
    assert c[2] == 1.0 and c[3] == 0.75
    rng, f1s = f1_range_over_repeats([True, True, False, False], runs)
    assert len(f1s) == 5 and rng >= 0


# ---------- конвейер и журнал ----------

def test_query_all_resumes_from_log(tmp_path):
    pairs = [CodePair(str(i), "int a;", "int b;", bool(i % 2), dataset="t") for i in range(4)]
    log = ResponseLog(tmp_path / "r.jsonl")
    c1 = MockClient(responder=lambda p, t, n: "Yes")
    query_all(c1, pairs, "P0", 0.3, 2, log, progress=False)
    assert len(c1.calls) == 8
    c2 = MockClient(responder=lambda p, t, n: "No")
    recs = query_all(c2, pairs, "P0", 0.3, 2, ResponseLog(tmp_path / "r.jsonl"), progress=False)
    assert not c2.calls and recs[0][0]["verdict"] is True


def test_stratified_sample_limits_cells():
    pairs = [CodePair(str(i), "a b c", "a b c", i % 2 == 0, similarity=(i % 5) / 5) for i in range(100)]
    s = stratified_sample(pairs, per_cell=3)
    assert len(s) <= 5 * 2 * 3


@pytest.mark.skipif(not os.environ.get("OLLAMA_MODEL"), reason="нет локальной модели (OLLAMA_MODEL)")
def test_live_ollama_type2():
    from llm_clone_judge import OllamaClient
    a, b = load("ex2_type2", "java")
    v = LLMJudge(OllamaClient(os.environ["OLLAMA_MODEL"]), "P0", 0.0).judge(a, b, "java")
    assert v.is_clone is True


# ---------- пакетный режим и эталонная проверка ----------

REF = Path(__file__).resolve().parents[1] / "data" / "reference"


@pytest.mark.parametrize("name", ["small", "medium"])
def test_batch_matches_reference(name):
    """Детерминированный режим (только детектор) должен совпадать с эталонным выходом."""
    from llm_clone_judge.batch import compare_with_reference, run_batch
    from llm_clone_judge.datasets import load_pairs
    result = run_batch(load_pairs(REF / f"input_{name}.json"), model="none")
    expected = json.loads((REF / f"expected_{name}.json").read_text(encoding="utf-8"))
    assert compare_with_reference(result, expected) == []


def test_batch_csv_equals_json():
    """Импорт из CSV даёт тот же результат, что и из JSON."""
    from llm_clone_judge.batch import compare_with_reference, run_batch
    from llm_clone_judge.datasets import load_pairs
    a = run_batch(load_pairs(REF / "input_small.csv"), model="none")
    b = run_batch(load_pairs(REF / "input_small.json"), model="none")
    assert compare_with_reference(a, b) == []


def test_reference_check_detects_difference():
    from llm_clone_judge.batch import compare_with_reference, run_batch
    from llm_clone_judge.datasets import load_pairs
    expected = json.loads((REF / "expected_small.json").read_text(encoding="utf-8"))
    result = run_batch(load_pairs(REF / "input_small.json"), model="none", high=1.01)  # другой порог
    assert compare_with_reference(result, expected)  # расхождение найдено


def test_batch_with_mock_llm_decides_ambiguous_pairs():
    from llm_clone_judge.batch import run_batch
    from llm_clone_judge.datasets import load_pairs
    result = run_batch(load_pairs(REF / "input_small.json"), model="mock")  # заглушка всегда отвечает «No»
    routed = [r for r in result["pairs"] if r["route"] == "llm"]
    assert routed and all(r["verdict"] is False for r in routed)
    assert result["summary"]["undecided"] == 0


# --- Многокритериальный выбор конфигурации судьи (модуль pareto) ---
from llm_clone_judge.pareto import dominates, pareto, choose, load_model

_CRIT = [{"name": "q", "goal": "maximize"}, {"name": "cost", "goal": "minimize"}]


def test_dominates_respects_goal_direction():
    assert dominates({"q": 0.9, "cost": 0.5}, {"q": 0.8, "cost": 0.6}, _CRIT)
    assert not dominates({"q": 0.9, "cost": 0.7}, {"q": 0.8, "cost": 0.6}, _CRIT)
    assert not dominates({"q": 0.9, "cost": 0.5}, {"q": 0.9, "cost": 0.5}, _CRIT)  # равные не доминируют


def test_pareto_and_choice_on_small_model():
    alts = [{"name": "a", "scores": {"q": 0.9, "cost": 1.0}},
            {"name": "b", "scores": {"q": 0.8, "cost": 0.5}},
            {"name": "c", "scores": {"q": 0.7, "cost": 0.6}}]   # c доминируется b
    res = {v["name"]: v for v in pareto(_CRIT, alts)}
    assert res["a"]["nodominated"] and res["b"]["nodominated"]
    assert not res["c"]["nodominated"] and res["c"]["linkedTo"] == ["b"]
    assert choose(_CRIT, alts, {"q": 0.85}) == "a"
    assert choose(_CRIT, alts, order=["cost", "q"]) == "b"


def test_reference_decision_model_xml_equals_json_and_expected():
    import json
    base = Path(__file__).resolve().parent.parent / "data" / "decision"
    cx, ax = load_model(str(base / "judge_configs.xml"))
    cj, aj = load_model(str(base / "judge_configs.json"))
    assert cx == cj and ax == aj
    ref = json.loads((base / "expected_pareto.json").read_text(encoding="utf-8"))
    front = [v["name"] for v in pareto(cx, ax) if v["nodominated"]]
    assert front == ref["pareto"] and len(front) == 6
    assert choose(cx, ax, {"cons5": 0.9}, ["llm_share", "f1_cn", "f1_bcb"]) == ref["choice"] == "Mistral_P2_2st"
