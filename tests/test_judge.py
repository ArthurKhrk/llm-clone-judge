"""Модульные тесты прототипа LLM-судьи.

Три примера из задания (data/examples):
  ex1_codenet — пример в духе CN-random: два принятых решения одной задачи (клон по разметке CodeNet);
  ex2_type2   — Type-2: переименованные идентификаторы;
  ex3_type4   — Type-4: одна задача, разные алгоритмы (Кадане O(n) и перебор O(n^2)).
Тесты не требуют LLM: модель заменена заглушкой MockClient. Живой тест с Ollama
запускается, только если задана переменная окружения OLLAMA_MODEL.
"""
# ^ Описание файла: модульные тесты всех частей судьи. Настоящая модель не нужна — её заменяет заглушка.

# json — чтение эталонных файлов результата (expected_*.json).
import json
# os — доступ к переменным окружения (нужен, чтобы понять, есть ли локальная модель Ollama).
import os
# Path — удобная работа с путями к файлам.
from pathlib import Path

# pytest — запускает функции test_*; даёт approx, raises, parametrize, skipif.
import pytest

# Основные классы и функции пакета: судья, заглушка модели, двухэтапная схема, схожесть, дискриминатор.
from llm_clone_judge import LLMJudge, MockClient, TwoStageDetector, lexical_similarity, parse_verdict
# CodePair — одна пара фрагментов кода с меткой; stratified_sample — выборка «понемногу из каждой ячейки».
from llm_clone_judge.datasets import CodePair, stratified_sample
# parse_answer — расширенный дискриминатор: кроме «да/нет» достаёт оценку схожести и тип клона.
from llm_clone_judge.discriminator import parse_answer
# aggregate — голосование по нескольким ответам модели.
from llm_clone_judge.judge import aggregate
# Метрики: матрица ошибок (TP/FP/TN/FN), кривая согласованности cons@k, разброс F1 между повторами.
from llm_clone_judge.metrics import confusion, consistency_curve, f1_range_over_repeats
# Нормализация (имена -> ID) и простая токенизация.
from llm_clone_judge.normalize import normalize_tokens, tokenize
# PROMPTS — словарь шаблонов P0–P3; build_prompt — подставляет код в шаблон.
from llm_clone_judge.prompts import PROMPTS, build_prompt
# ResponseLog — журнал ответов модели в файле; query_all — опрашивает модель по всем парам с учётом журнала.
from llm_clone_judge.runner import ResponseLog, query_all
# Расстояние Левенштейна, номер диапазона схожести и коэффициент схожести по спискам токенов.
from llm_clone_judge.similarity import levenshtein, similarity_bin, token_ratio
# route — маршрут пары на первом этапе; simulate_offline — оценка двухэтапной схемы по готовым ответам.
from llm_clone_judge.two_stage import route, simulate_offline

# Папка с тремя примерами задания: от tests/ поднимаемся на уровень выше -> data/examples.
EX = Path(__file__).resolve().parents[1] / "data" / "examples"


# Вспомогательная функция: читает оба фрагмента примера ex (файлы a.<ext> и b.<ext>).
def load(ex, ext):
    # Возвращает пару строк (код a, код b).
    return (EX / ex / f"a.{ext}").read_text(encoding="utf-8"), (EX / ex / f"b.{ext}").read_text(encoding="utf-8")


# ---------- нормализация и схожесть ----------

# Проверяет нормализацию Java-кода: комментарии (// и /* */) удаляются, имена переменных
# становятся «ID», а тип int, числа и знаки остаются.
def test_comments_removed_and_ids_normalized():
    # Нормализуем строчку Java с двумя видами комментариев.
    toks = normalize_tokens("int x = 1; // comment\n/* block */ y = x + 2;", "java")
    # В результате нет слов comment и block; x и y превратились в ID.
    assert toks == ["int", "ID", "=", "1", ";", "ID", "=", "ID", "+", "2", ";"]


# Проверяет, что для Python ключевые слова (def, return) не заменяются на ID,
# а комментарий после «#» выбрасывается.
def test_python_tokenizer_keeps_keywords():
    # Маленькая функция на Python с комментарием в конце.
    toks = normalize_tokens("def f(a):\n    return a  # c", "python")
    # f и a стали ID, def и return сохранились, комментарий «c» исчез.
    assert toks == ["def", "ID", "(", "ID", ")", ":", "return", "ID"]


# Проверяет расстояние Левенштейна на классическом учебном примере и формулу схожести
# ratio = (max_len - расстояние) / max_len, в том числе крайний случай двух пустых списков.
def test_levenshtein_basic():
    # kitten -> sitting: 2 замены (k->s, e->i) и 1 вставка (g) = 3.
    assert levenshtein(list("kitten"), list("sitting")) == 3
    # Два пустых фрагмента считаем полностью одинаковыми (схожесть 1, а не деление на ноль).
    assert token_ratio([], []) == 1.0
    # Длина 2, отличие в 1 токене: (2 - 1) / 2 = 0,5.
    assert token_ratio(["a", "b"], ["a", "c"]) == 0.5


# Проверяет разбиение схожести на диапазоны, как в статье: [0;0,2), [0,2;0,4), ..., [0,8;1,0) и отдельно [1,0].
# Важно: левая граница входит в диапазон, правая — нет.
def test_bins():
    # Ровно 1,0 — отдельный диапазон «полное совпадение».
    assert similarity_bin(1.0) == "[1.0]"
    # 0,95 — в последнем «обычном» диапазоне.
    assert similarity_bin(0.95) == "[0.8,1.0)"
    # 0 — в самом первом диапазоне.
    assert similarity_bin(0.0) == "[0.0,0.2)"
    # 0,4 — граница: попадает в диапазон, который с неё начинается.
    assert similarity_bin(0.4) == "[0.4,0.6)"


# Проверяет на примере ex2 (клон типа 2): исходные токены разные (другие имена),
# но после нормализации код одинаков — схожесть 1,0.
def test_example_type2_is_identical_after_normalization():
    # Загружаем две Java-сортировки с разными именами.
    a, b = load("ex2_type2", "java")
    assert tokenize(a) != tokenize(b)  # исходные токены различаются
    # После замены имён на ID — полное совпадение.
    assert lexical_similarity(a, b, "java") == pytest.approx(1.0)


# Проверяет на примере ex3 (клон типа 4, разные алгоритмы), что лексическая схожесть низкая.
# Это главный довод работы: простой детектор такие клоны не видит, нужен LLM-судья.
def test_example_type4_has_low_lexical_similarity():
    # Загружаем две Python-функции (алгоритм Кадане и перебор).
    a, b = load("ex3_type4", "py")
    # Считаем их лексическую схожесть.
    s = lexical_similarity(a, b, "python")
    assert s < 0.6  # традиционный лексический детектор этот клон не находит


# Проверяет на примере ex1 (два решения задачи CodeNet), что схожесть средняя —
# ни явный клон, ни явно разный код.
def test_example_codenet_is_ambiguous():
    # Загружаем два Java-решения одной задачи.
    a, b = load("ex1_codenet", "java")
    # Считаем схожесть.
    s = lexical_similarity(a, b, "java")
    assert 0.3 < s < 0.8  # попадает в «серую зону» — именно для неё нужен LLM-судья


# ---------- промпты ----------

# Проверяет промпт P0: он дословно взят у авторов (exact = True), код стоит в начале,
# сначала code1, потом code2, а заканчивается просьбой ответить только «yes» или «no».
def test_prompt_p0_exact_and_contains_code():
    # Берём пример ex2, чтобы в промпте был узнаваемый код.
    a, b = load("ex2_type2", "java")
    # Собираем запрос P0.
    p = build_prompt("P0", a, b)
    # Флаг «шаблон точно как у авторов».
    assert PROMPTS["P0"].exact
    # Конец запроса — дословная фраза из статьи.
    assert p.endswith("answer with yes or no and no explanation.")
    # Начало запроса — оба фрагмента в формате авторов.
    assert p.startswith("code1:\n{" + a + "}\ncode2:\n{" + b + "}")
    # В тексте есть имена методов из обоих фрагментов — значит, код действительно подставился.
    assert "bubbleSort" in p and "sortValues" in p
    # code1 стоит раньше code2.
    assert p.index("code1:") < p.index("code2:")


# Проверяет собственные промпты P4 и P5 (поиск списывания): они не выдаются за шаблоны авторов
# (exact = False), спрашивают именно о списывании, а код стоит между вступлением и вопросом.
@pytest.mark.parametrize("pid", ["P4", "P5"])
def test_own_plagiarism_prompts(pid):
    # Тот же пример ex2, что и в тесте P0.
    a, b = load("ex2_type2", "java")
    # Собираем запрос.
    p = build_prompt(pid, a, b)
    # Шаблон собственный, а не дословно авторский.
    assert not PROMPTS[pid].exact
    # Вопрос — о списывании («copied from the other»), а не о клонах.
    assert "copied from the other" in p and "clone" not in p
    # Вступление говорит, что общий алгоритм и шаблонный код сами по себе не плагиат.
    assert "neither of these alone means plagiarism" in p
    # Код стоит после вступления и перед вопросом.
    assert p.index("plagiarism") < p.index("code1:") < p.index("code2:") < p.index("copied from")
    # Ответ P4 — без объяснений, как в P0; ответ P5 — в последней строке «Answer: yes/no».
    assert p.endswith("no explanation.") if pid == "P4" else p.endswith("'Answer: no'.")


# Проверяет, что дискриминатор понимает форму ответа, которую просит P5.
def test_p5_answer_line_is_parsed():
    # Рассуждение, затем строка с ответом — ответ «да».
    assert parse_verdict("The loops differ only in names.\nAnswer: yes") is True
    # То же с ответом «нет».
    assert parse_verdict("Different algorithms are used.\nAnswer: no") is False


# Проверяет промпты с рассуждением P1, P2, P3: у них наоборот — сначала инструкция
# («only output yes or no»), а код в конце. Тест запускается 3 раза — для каждого промпта.
@pytest.mark.parametrize("pid", ["P1", "P2", "P3"])
def test_cot_prompts_put_code_after_instruction(pid):
    # Вместо настоящего кода — короткие метки «A();» и «B();», чтобы легко найти их в тексте.
    p = build_prompt(pid, "A();", "B();")
    # Инструкция «only output ...» встречается раньше, чем блок с code1.
    assert p.lower().index("only output") < p.index("code1:\n{A();}")
    # Запрос заканчивается блоком code2 и переводом строки — как в файлах авторов.
    assert p.endswith("code2:\n{B();}\n")


# Проверяет, что при неизвестном номере промпта (P9) программа сразу сообщает об ошибке,
# а не отправляет модели пустой запрос.
def test_unknown_prompt():
    # Ожидаем исключение ValueError внутри блока with.
    with pytest.raises(ValueError):
        # Промпта P9 не существует.
        build_prompt("P9", "a", "b")


# ---------- дискриминатор ----------

# Проверяет правила дискриминатора на 10 видах ответов модели: регистр букв, «Result:», жирный
# шрифт Markdown, пустой ответ, «Maybe», противоречие и неуверенный ответ. Тест запускается 10 раз.
@pytest.mark.parametrize("text,expected", [
    # Простые «да» и «нет»; «да» с пояснением после запятой — тоже «да».
    ("Yes", True), ("No.", False), ("yes, they solve the same problem", True),
    # Жирный шрифт ** не мешает; рассуждение + итоговая строка «Result: yes» -> «да».
    ("**Result: No**", False), ("Reasoning ...\nBoth sort arrays.\nResult: yes", True),
    # Заглавные буквы не мешают; пустой ответ и «Maybe» — не распознаны.
    ("Answer: NO", False), ("", None), ("Maybe", None),
    ("Yes.\n...\nResult: no", None),  # противоречие -> не распознано
    # Рассуждение без чёткого «да/нет» -> не распознано.
    ("I think they are probably similar but it depends", None),
])  # конец списка случаев
def test_discriminator(text, expected):
    # Сравниваем через «is», чтобы None и False не путались.
    assert parse_verdict(text) is expected


# Проверяет расширенный разбор ответа (для промпта P2): кроме вердикта достаются оценка схожести
# 8/10 -> 0,8, тип клона и текст рассуждения.
def test_parse_answer_extracts_score_and_type():
    # Типичный ответ модели на P2: оценка, тип, объяснение, итог.
    pa = parse_answer("Similarity score: 8/10\nClone type: Type-3\nBoth compute sums.\nResult: yes")
    # Вердикт «да», оценка переведена в долю (8 из 10 = 0,8), тип клона Type-3.
    assert pa.verdict is True and pa.llm_score == pytest.approx(0.8) and pa.clone_type == "Type-3"
    # Объяснение модели сохранено в поле rationale.
    assert "compute sums" in pa.rationale


# ---------- агрегирование и судья ----------

# Проверяет правило голосования: большинство побеждает; при ничьей решает tie_break;
# нераспознанные ответы (None) не считаются; если распознанных нет — итог None.
def test_aggregate_majority_and_ties():
    # 2 «да» против 1 «нет» -> «клон», согласие 2/3.
    assert aggregate([True, True, False]) == (True, pytest.approx(2 / 3))
    # Ничья 1:1, правило tie_break=False -> «не клон».
    assert aggregate([True, False], tie_break=False)[0] is False
    # Ни одного распознанного ответа -> решения нет.
    assert aggregate([None, None])[0] is None
    # None пропускается, остаётся один голос «да» -> «клон».
    assert aggregate([None, True])[0] is True


# Проверяет работу судьи целиком на трёх примерах задания с подставными ответами модели:
# правильный вердикт, число обращений к модели = числу повторов, формат промпта
# и наличие лексической схожести в объяснении. Тест запускается 3 раза — по примеру на запуск.
@pytest.mark.parametrize("ex,ext,lang,answers,expected", [
    # ex1: один ответ «Yes» -> клон.
    ("ex1_codenet", "java", "java", ["Yes"], True),
    # ex2: один ответ «Result: yes» -> клон.
    ("ex2_type2", "java", "java", ["Result: yes"], True),
    # ex3: три ответа (да, да, нет) -> большинство «да» -> клон.
    ("ex3_type4", "py", "python", ["Both find the maximum subarray sum.\nResult: yes", "Result: yes", "Result: no"], True),
])  # конец списка случаев
def test_judge_on_examples(ex, ext, lang, answers, expected):
    # Читаем код примера.
    a, b = load(ex, ext)
    # Заглушка вернёт ответы из списка answers по очереди.
    client = MockClient(script=answers)
    # Судья с промптом P2, температурой 0,3 и числом повторов = числу заготовленных ответов.
    v = LLMJudge(client, "P2", 0.3, n_repeats=len(answers)).judge(a, b, lang)
    # Итоговый вердикт совпадает с ожидаемым.
    assert v.is_clone is expected
    # Модель спросили ровно столько раз, сколько повторов задано.
    assert len(client.calls) == len(answers)
    # В первом отправленном запросе есть оба фрагмента в формате авторов.
    assert "code1:\n{" in client.calls[0] and "code2:\n{" in client.calls[0]
    # Объяснение судьи упоминает лексическую схожесть.
    assert "Лексическая схожесть" in v.rationale
    # Схожесть — всегда число от 0 до 1.
    assert 0.0 <= v.lexical_similarity <= 1.0


# Проверяет, что на непонятный ответ модели судья честно говорит «не определено»,
# а не угадывает «клон» или «не клон».
def test_judge_unrecognized_answer():
    # Модель отвечает уклончиво: нет ни «да», ни «нет».
    v = LLMJudge(MockClient(script=["It depends on the context."]), "P0").judge("int a;", "int b;")
    # Вердикта нет, текстовая метка — «не определено».
    assert v.is_clone is None and v.label == "не определено"


# ---------- двухэтапная схема ----------

# Проверяет правило маршрутизации первого этапа при порогах low = 0,2 и high = 0,9:
# sim >= 0,9 -> клон; sim < 0,2 -> не клон; между ними -> решения нет, пара идёт к LLM.
def test_route():
    # Высокая схожесть -> клон без модели.
    assert route(0.95, 0.2, 0.9).stage == "lexical-clone"
    # Низкая схожесть -> не клон без модели.
    assert route(0.1, 0.2, 0.9).stage == "lexical-nonclone"
    # Средняя схожесть -> решение не принято (None), нужна модель.
    assert route(0.5, 0.2, 0.9).decision is None


# Проверяет главное преимущество двухэтапной схемы: для клона типа 2 (sim = 1) модель
# не вызывается вовсе, а для клона типа 4 (низкая sim) вызывается ровно один раз.
def test_two_stage_skips_llm_for_type2_and_calls_it_for_type4():
    # Заглушка с одним ответом «да».
    client = MockClient(script=["Result: yes"])
    # Двухэтапный детектор с порогами 0,2 и 0,9.
    det = TwoStageDetector(LLMJudge(client, "P2"), low=0.2, high=0.9)
    # Сначала пример типа 2.
    a, b = load("ex2_type2", "java")
    # Прогоняем его через детектор.
    v = det.detect(a, b, "java")
    # Клон найден лексически, к модели не обращались (список вызовов пуст).
    assert v.is_clone and v.source == "lexical" and not client.calls
    # Теперь пример типа 4.
    a, b = load("ex3_type4", "py")
    # Прогоняем его через детектор.
    v = det.detect(a, b, "python")
    # Решала модель, вызов был ровно один, и счётчик вызовов детектора тоже равен 1.
    assert v.is_clone and v.source == "llm" and len(client.calls) == 1 and det.llm_calls == 1


# Проверяет оценку двухэтапной схемы «по журналу» (без новых вызовов модели): доля пар,
# ушедших в LLM, экономия вызовов и F1. Из 5 пар в «серую зону» [0,2; 0,9) попадают 2 (0,5 и 0,4).
def test_simulate_offline_counts():
    # Лексическая схожесть пяти пар.
    sims = [1.0, 0.95, 0.5, 0.4, 0.1]
    # Правильные ответы (разметка).
    y = [True, True, True, False, False]
    # Что ответила бы LLM на каждую пару (на последней она ошибается).
    llm = [True, True, True, False, True]
    # Время ответа модели — по 1 секунде на пару; пороги 0,2 и 0,9.
    res = simulate_offline(sims, y, llm, [1.0] * 5, low=0.2, high=0.9)
    # В LLM ушло 2 из 5 = 0,4, значит сэкономлено 60 % вызовов.
    assert res["llm_share"] == 0.4 and res["calls_saved"] == 0.6
    assert res["f1"] == 1.0  # LLM ошибся на паре 0.1, но её отсёк детектор


# ---------- метрики ----------

# Проверяет два способа учёта нераспознанных ответов (None): считать их ответом «нет»
# (unknown_as=False) или исключать из подсчёта (по умолчанию, как у авторов статьи).
def test_confusion_and_f1():
    # Разметка: да, да, нет, нет. Ответы: да, ?, да, нет. «?» считаем как «нет».
    s = confusion([True, True, False, False], [True, None, True, False], unknown_as=False)
    # TP=1, пропуск FN=1 (это бывший «?»), ложная тревога FP=1, TN=1, нераспознанных 1.
    assert (s.tp, s.fn, s.fp, s.tn, s.unknown) == (1, 1, 1, 1, 1)
    # P = 1/2, R = 1/2 -> F1 = 0,5.
    assert s.f1 == pytest.approx(0.5)
    s = confusion([True, True, False, False], [True, None, True, False])  # как у авторов: исключить
    # «?» выброшен: пропусков нет (FN=0), но в unknown он всё равно учтён.
    assert (s.tp, s.fn, s.fp, s.tn, s.unknown) == (1, 0, 1, 1, 1)
    # P = 1/2, R = 1 -> F1 = 2·0,5·1 / 1,5 = 2/3.
    assert s.f1 == pytest.approx(2 / 3)


# Проверяет метрику согласованности cons@k (RQ2): доля пар, у которых первые k ответов одинаковы,
# и разброс F1 между пятью повторами (как табл. 7 статьи).
def test_consistency():
    # 4 пары по 5 ответов: всегда «да»; «да» с одним «нет» на 3-м месте; всегда «нет»; всегда «?».
    runs = [[True] * 5, [True, True, False, True, True], [False] * 5, [None, None, None, None, None]]
    # Считаем cons@2 ... cons@5.
    c = consistency_curve(runs, 5)
    # Первые 2 ответа совпадают у всех 4 пар (1,0); первые 3 — у 3 из 4 (вторая пара «сломалась»): 0,75.
    assert c[2] == 1.0 and c[3] == 0.75
    # F1 отдельно по каждому из 5 повторов и размах max − min.
    rng, f1s = f1_range_over_repeats([True, True, False, False], runs)
    # Получено 5 значений F1, размах не может быть отрицательным.
    assert len(f1s) == 5 and rng >= 0


# ---------- конвейер и журнал ----------

# Проверяет «продолжение с места остановки»: все ответы пишутся в журнал, и при повторном
# запуске модель заново не опрашивается — ответы берутся из журнала. Это важно для Kaggle (лимит 12 ч).
# tmp_path — временная папка, которую pytest создаёт для теста и потом удаляет.
def test_query_all_resumes_from_log(tmp_path):
    # 4 одинаковые пары с id 0..3; метка — «клон» у нечётных.
    pairs = [CodePair(str(i), "int a;", "int b;", bool(i % 2), dataset="t") for i in range(4)]
    # Новый журнал в файле r.jsonl.
    log = ResponseLog(tmp_path / "r.jsonl")
    # Первая заглушка на всё отвечает «Yes».
    c1 = MockClient(responder=lambda p, t, n: "Yes")
    # Опрос: промпт P0, температура 0,3, 2 повтора на пару, без печати прогресса.
    query_all(c1, pairs, "P0", 0.3, 2, log, progress=False)
    # 4 пары × 2 повтора = 8 обращений к модели.
    assert len(c1.calls) == 8
    # Вторая заглушка отвечала бы «No» — так мы увидим, откуда взят ответ.
    c2 = MockClient(responder=lambda p, t, n: "No")
    # Тот же прогон, но журнал открыт заново из того же файла.
    recs = query_all(c2, pairs, "P0", 0.3, 2, ResponseLog(tmp_path / "r.jsonl"), progress=False)
    # Вторая модель ни разу не вызвана, а в записях старый ответ «Yes» (True).
    assert not c2.calls and recs[0][0]["verdict"] is True


# Проверяет сокращённую выборку: из каждой ячейки «диапазон схожести × метка» берётся
# не больше per_cell пар, поэтому распределение по диапазонам сохраняется, а пар становится меньше.
def test_stratified_sample_limits_cells():
    # 100 пар; схожесть 0; 0,2; 0,4; 0,6; 0,8 по кругу (5 диапазонов), метка чередуется (2 значения).
    pairs = [CodePair(str(i), "a b c", "a b c", i % 2 == 0, similarity=(i % 5) / 5) for i in range(100)]
    # Берём не больше 3 пар из каждой ячейки.
    s = stratified_sample(pairs, per_cell=3)
    # Максимум 5 диапазонов × 2 метки × 3 пары = 30.
    assert len(s) <= 5 * 2 * 3


# «Живой» тест с настоящей моделью Ollama: проверяет, что модель признаёт клон типа 2 клоном.
# Он ПРОПУСКАЕТСЯ (skipped), если не задана переменная окружения OLLAMA_MODEL — то есть
# на обычном компьютере без установленной модели. Поэтому в итоге и бывает «1 skipped».
@pytest.mark.skipif(not os.environ.get("OLLAMA_MODEL"), reason="нет локальной модели (OLLAMA_MODEL)")
def test_live_ollama_type2():
    # Клиент для Ollama импортируем только здесь: остальным тестам он не нужен.
    from llm_clone_judge import OllamaClient
    # Пример с переименованными идентификаторами.
    a, b = load("ex2_type2", "java")
    # Настоящая модель, промпт P0, температура 0 (самые предсказуемые ответы).
    v = LLMJudge(OllamaClient(os.environ["OLLAMA_MODEL"]), "P0", 0.0).judge(a, b, "java")
    # Ожидаем вердикт «клон».
    assert v.is_clone is True


# ---------- пакетный режим и эталонная проверка ----------

# Папка с эталонными входами и ожидаемыми выходами: data/reference.
REF = Path(__file__).resolve().parents[1] / "data" / "reference"


# Проверяет пакетный режим без модели (model="none"): результат на наборах small и medium
# должен совпасть с сохранёнными эталонами — схожесть, маршрут и вердикт каждой пары.
# Тест запускается 2 раза: для small и для medium.
@pytest.mark.parametrize("name", ["small", "medium"])
def test_batch_matches_reference(name):
    """Детерминированный режим (только детектор) должен совпадать с эталонным выходом."""
    # Функции пакетного прогона и сравнения с эталоном.
    from llm_clone_judge.batch import compare_with_reference, run_batch
    # Чтение входного файла пар.
    from llm_clone_judge.datasets import load_pairs
    # Прогоняем input_<name>.json только лексическим детектором.
    result = run_batch(load_pairs(REF / f"input_{name}.json"), model="none")
    # Читаем ожидаемый результат expected_<name>.json.
    expected = json.loads((REF / f"expected_{name}.json").read_text(encoding="utf-8"))
    # Пустой список расхождений = полное совпадение с эталоном.
    assert compare_with_reference(result, expected) == []


# Проверяет, что вход можно давать и в CSV, и в JSON — результат одинаковый.
def test_batch_csv_equals_json():
    """Импорт из CSV даёт тот же результат, что и из JSON."""
    # Функции пакетного прогона и сравнения.
    from llm_clone_judge.batch import compare_with_reference, run_batch
    # Чтение пар из файла.
    from llm_clone_judge.datasets import load_pairs
    # Прогон по CSV-версии набора small.
    a = run_batch(load_pairs(REF / "input_small.csv"), model="none")
    # Прогон по JSON-версии того же набора.
    b = run_batch(load_pairs(REF / "input_small.json"), model="none")
    # Расхождений нет.
    assert compare_with_reference(a, b) == []


# Проверяет саму проверку: если результат действительно другой (порог high = 1,01 — ни одна пара
# не станет «лексическим клоном»), сравнение с эталоном обязано найти расхождения.
def test_reference_check_detects_difference():
    # Функции пакетного прогона и сравнения.
    from llm_clone_judge.batch import compare_with_reference, run_batch
    # Чтение пар из файла.
    from llm_clone_judge.datasets import load_pairs
    # Эталон, посчитанный с обычными порогами.
    expected = json.loads((REF / "expected_small.json").read_text(encoding="utf-8"))
    result = run_batch(load_pairs(REF / "input_small.json"), model="none", high=1.01)  # другой порог
    assert compare_with_reference(result, expected)  # расхождение найдено


# Проверяет пакетный режим с моделью (здесь заглушка "mock"): неоднозначные пары отправляются
# на второй этап и получают вердикт, так что нерешённых пар не остаётся.
def test_batch_with_mock_llm_decides_ambiguous_pairs():
    # Функция пакетного прогона.
    from llm_clone_judge.batch import run_batch
    # Чтение пар из файла.
    from llm_clone_judge.datasets import load_pairs
    result = run_batch(load_pairs(REF / "input_small.json"), model="mock")  # заглушка всегда отвечает «No»
    # Отбираем пары, которые первый этап отправил к модели.
    routed = [r for r in result["pairs"] if r["route"] == "llm"]
    # Такие пары есть, и все получили вердикт «не клон» (как ответила заглушка).
    assert routed and all(r["verdict"] is False for r in routed)
    # В сводке нет ни одной пары без решения.
    assert result["summary"]["undecided"] == 0


# --- Многокритериальный выбор конфигурации судьи (модуль pareto) ---
# Функции: доминирование, построение множества Парето, выбор лучшей альтернативы, чтение модели из файла.
from llm_clone_judge.pareto import dominates, pareto, choose, load_model

# Два тестовых критерия: качество q — чем больше, тем лучше; стоимость cost — чем меньше, тем лучше.
_CRIT = [{"name": "q", "goal": "maximize"}, {"name": "cost", "goal": "minimize"}]


# Проверяет определение доминирования: a доминирует b, если a не хуже по всем критериям
# и строго лучше хотя бы по одному — с учётом того, что cost нужно уменьшать.
def test_dominates_respects_goal_direction():
    # Качество выше и стоимость ниже -> доминирует.
    assert dominates({"q": 0.9, "cost": 0.5}, {"q": 0.8, "cost": 0.6}, _CRIT)
    # Качество выше, но стоимость тоже выше (хуже) -> не доминирует.
    assert not dominates({"q": 0.9, "cost": 0.7}, {"q": 0.8, "cost": 0.6}, _CRIT)
    assert not dominates({"q": 0.9, "cost": 0.5}, {"q": 0.9, "cost": 0.5}, _CRIT)  # равные не доминируют


# Проверяет построение множества Парето и выбор на нём: с ограничением (q >= 0,85)
# и с лексикографическим порядком (сначала дешевле, потом качественнее).
def test_pareto_and_choice_on_small_model():
    # Альтернатива a: лучшее качество, но дорогая.
    alts = [{"name": "a", "scores": {"q": 0.9, "cost": 1.0}},
            # b: качество пониже, зато самая дешёвая.
            {"name": "b", "scores": {"q": 0.8, "cost": 0.5}},
            {"name": "c", "scores": {"q": 0.7, "cost": 0.6}}]   # c доминируется b
    # Результат pareto превращаем в словарь «имя -> описание», чтобы удобно обращаться.
    res = {v["name"]: v for v in pareto(_CRIT, alts)}
    # a и b никем не доминируются — они в множестве Парето.
    assert res["a"]["nodominated"] and res["b"]["nodominated"]
    # c доминируется, и в поле linkedTo указано, кем именно — b.
    assert not res["c"]["nodominated"] and res["c"]["linkedTo"] == ["b"]
    # Ограничение q >= 0,85 оставляет только a.
    assert choose(_CRIT, alts, {"q": 0.85}) == "a"
    # Без ограничений, но сначала смотрим на стоимость -> побеждает самая дешёвая b.
    assert choose(_CRIT, alts, order=["cost", "q"]) == "b"


# Проверяет реальную модель выбора конфигурации судьи из data/decision: XML и JSON-версии
# одинаковы, множество Парето (9 из 252 конфигураций) и итоговый выбор совпадают с эталоном.
def test_reference_decision_model_xml_equals_json_and_expected():
    # Модуль json для чтения эталона.
    import json
    # Папка data/decision с моделью выбора.
    base = Path(__file__).resolve().parent.parent / "data" / "decision"
    # Критерии и альтернативы из XML-файла.
    cx, ax = load_model(str(base / "judge_configs.xml"))
    # Критерии и альтернативы из JSON-файла.
    cj, aj = load_model(str(base / "judge_configs.json"))
    # Оба формата описывают одну и ту же модель.
    assert cx == cj and ax == aj
    # Эталонный ответ: какие конфигурации в множестве Парето и какая выбрана.
    ref = json.loads((base / "expected_pareto.json").read_text(encoding="utf-8"))
    # Имена недоминируемых конфигураций.
    front = [v["name"] for v in pareto(cx, ax) if v["nodominated"]]
    # Совпадает с эталоном; их ровно 9 из 252.
    assert front == ref["pareto"] and len(front) == 9 and len(ax) == 252
    # Ограничения: F1 не ниже, чем у Mistral с P0 без двухэтапной схемы (0,765 и 0,798); затем порядок:
    # меньше доля вызовов модели, выше F1 на сырой версии, выше F1 без шаблонов.
    # Итог совпадает с эталоном — Mistral с шаблоном P0 в двухэтапной схеме с порогами 0,3 и 0,7.
    assert choose(cx, ax, {"f1_raw": 0.765, "f1_clean": 0.798}, ["llm_share", "f1_raw", "f1_clean"]) \
        == ref["choice"] == "Mistral_P0_2st_0.3_0.7"
