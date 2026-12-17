# Наборы входных и выходных файлов по номерам экспериментов

Сводка всех выходных таблиц — `Сводка_результатов.xlsx` (листы с пояснениями).
CSV: разделитель «;», десятичная запятая, кодировка UTF-8 с BOM (открываются в Excel двойным щелчком).
Журналы `responses.jsonl` — по строке на вызов модели (модель, промпт, температура, пара, повтор, ответ, вердикт, время).

| № | Эксперимент | Вход | Выход | Команда |
| --- | --- | --- | --- | --- |
| 1 | Сверка расчёта с данными авторов (20 значений F1 табл. 3 статьи) | `LLM4CCD/`: `*testCase.json`, `results/*.csv` — архив авторов, Zenodo 15019503 | `authors_rq1_check.csv` | `python experiments/authors_results.py --root LLM4CCD --out results/authors` |
| 2 | RQ1: точность (Mistral 7B, Llama 3.1 8B; P0–P3; 163 пары на набор; T = 0,3) | `data/cn_random.jsonl`, `data/bcb_random.jsonl`, `data/prompts_authors.json` | `rq1_summary.csv`, `rq1_by_bin.csv`, журнал `responses.jsonl` (2608 вызовов) | `python experiments/run_experiments.py rq1 ... --per-cell 20` |
| 3 | RQ2: согласованность (43 пары; T = 0 / 0,3 / макс.; 5 повторов) | `data/cn_random.jsonl`, `data/prompts_authors.json` | `rq2_consistency.csv`, журнал `responses.jsonl` (5160 вызовов) | `python experiments/run_experiments.py rq2 ... --per-cell 5 --repeats 5` |
| 4 | Двухэтапная схема «детектор → LLM» | журнал RQ1 `rq1_responses.jsonl`; ответы авторов `LLM4CCD/results/*.csv` | наши прогоны, ответы авторов, только детектор | `run_experiments.py two-stage ...`, `authors_results.py`, `lexical_baseline.py` |
| 5 | Модульное тестирование: иллюстративный пример по шагам, три пары задания, эталонная проверка | `illustrative/` (функции A–D, `pairs.json`); `examples/` (3 пары кода); `input_small.json`/`.csv`, `input_medium.json` | `illustrative_out.json`, `examples_verdicts.csv`, `pytest_log.txt` (63 passed, 1 skipped); эталоны `expected_small.json`, `expected_medium.json` | ячейка 7 ноутбука; `python -m pytest -v tests`; `python -m llm_clone_judge batch вход/input_small.json --out out.json --check выход/expected_small.json` |
| 6 | Выбор конфигурации судьи: множество Парето (16 альтернатив, 4 критерия) | `judge_configs.xml` (формат DecisionModel), `judge_configs.json` | `expected_pareto.json` (флаг `nodominated`, `linkedTo`, выбор `Mistral_P2_2st`) | `python -m llm_clone_judge pareto вход/judge_configs.xml --out out.json --constraint "cons5>=0.9" --order llm_share,f1_cn,f1_bcb --check выход/expected_pareto.json` |

В папках `вход` экспериментов 2–3 лежат наборы с кодом `cn_random.jsonl`, `bcb_random.jsonl` (1400 пар) и тексты промптов `prompts_authors.json`; в эксперименте 1 — архив авторов `LLM4CCD` (описания пар и ответы моделей на Java-наборах).

Входные наборы `data/*.jsonl` и `prompts_authors.json` строятся из архива авторов скриптом
`python experiments/convert_authors.py --root LLM4CCD --out data` (детерминированно).
