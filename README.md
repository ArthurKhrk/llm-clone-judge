# llm-clone-judge — судья на основе языковой модели для поиска клонов в коде

Практическое задание 1.6 по дисциплине «Методы принятия решений»: «Исследование и прототипирование
алгоритмов выявления клонов и заимствований в программном коде с использованием LLM-судей на основе
статьи Zhu W. и др. 2025 года». Выполнил А. У. Хайретдинов, гр. 5140203/50102, СПбПУ;
руководитель — ст. преп. В. А. Пархоменко.

Программа получает пару фрагментов кода (Java, C, C++, Python) и выдаёт вердикт «клон / не клон»,
лексическую схожесть и обоснование. Очевидные пары решает лексическая схожесть по Левенштейну,
остальные — языковая модель голосованием по нескольким ответам. Отдельная команда выбирает
конфигурацию судьи по нескольким критериям (множество Парето).

Зависимости: только стандартная библиотека Python 3.8+; pytest — для тестов (есть в папке `wheels`
для установки без интернета); Ollama — только для живых вызовов модели.

## 1. Установка из репозитория

```bat
git clone https://github.com/ArthurKhrk/llm-clone-judge
cd llm-clone-judge
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

В Linux и macOS вместо `.venv\Scripts\activate` — `source .venv/bin/activate`.
Без интернета: `pip install --no-index --find-links wheels pytest`.

## 2. Проверка

```bat
python -m pytest -q tests
```
Ожидается `63 passed, 1 skipped` (пропущенный тест обращается к живой модели и включается
переменной окружения `OLLAMA_MODEL`).

Все проверки сразу — тесты, эталонные входы и выходы, выбор конфигурации и пересчёт экспериментов
по сохранённым ответам моделей (видеокарта и интернет не нужны):

```bat
python classroom_check.py
```
Последняя строка вывода — `ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ`. В Windows то же самое делает двойной щелчок по `run_check.bat`.

## 3. Иллюстративный пример (раздел 1 отчёта)

`data/illustrative/`: функция `A.py` (сумма циклом) и три функции для сравнения с ней —
`B.py` (переименование, клон), `C.py` (`sum`, клон), `D.py` (произведение, не клон).

```bat
python -m pytest -v tests/test_illustrative.py
python -m llm_clone_judge sim data/illustrative/A.py data/illustrative/C.py
python -m llm_clone_judge batch data/illustrative/pairs.json --out out.json
```
Ожидается: 20 тестов пройдены; схожесть A–C = 0,4211; две пары из трёх решены без модели.

## 4. Пакетная обработка и эталонная проверка

Команда `batch` принимает файл пар любого объёма в формате JSON, JSONL или CSV
(поля `id`, `code1`, `code2`, `language`, необязательно `label`) и пишет результат в JSON:

```bat
python -m llm_clone_judge batch data/reference/input_small.json --out out.json --check data/reference/expected_small.json
python -m llm_clone_judge batch data/reference/input_small.csv  --out out.json --check data/reference/expected_small.json
python -m llm_clone_judge batch data/reference/input_medium.json --out out.json --check data/reference/expected_medium.json
```
Каждая команда заканчивается строкой `ПРОВЕРКА ПРОЙДЕНА`.

## 5. Выбор конфигурации судьи (множество Парето)

16 конфигураций (2 модели × 4 шаблона запроса × {модель для всех пар, двухэтапная схема 0/0,6})
и 4 критерия (F-мера на CN-random и BCB-random — больше лучше, доля пар для модели — меньше лучше,
согласованность C₅ — больше лучше) записаны в `data/decision/` в формате XML DecisionModel и JSON:

```bat
python -m llm_clone_judge pareto data/decision/judge_configs.xml --out p.json --constraint "cons5>=0.9" --order llm_share,f1_cn,f1_bcb --check data/decision/expected_pareto.json
```
Результат: 6 недоминируемых конфигураций из 16, выбор `Mistral_P2_2st`.

## 6. Живая модель (необязательно)

```bat
ollama pull mistral:7b
python -m llm_clone_judge judge data/illustrative/A.py data/illustrative/C.py --model ollama:mistral:7b --prompt P2 --repeats 3 --two-stage --low 0 --high 0.6
```
На компьютере без видеокарты модель на 7 млрд параметров отвечает десятки секунд.
Полные прогоны (7768 вызовов) выполнены на Kaggle ноутбуком `kaggle_llm_clone_judge.ipynb`;
их журналы лежат в папке `наборы входных и выходных файлов`.

## Структура

```
llm_clone_judge/   пакет: normalize (лексемы), similarity (расстояние Левенштейна),
                   prompts (шаблоны P0–P3 авторов), connectors (Ollama, OpenAI-совместимый, заглушка),
                   discriminator (ответ -> голос), judge (голосование), two_stage (двухэтапная схема),
                   metrics, datasets (CSV/JSON/JSONL), runner, batch, pareto, cli
tests/             63 теста; test_illustrative.py — иллюстративный пример по шагам
data/illustrative/ иллюстративный пример;  data/reference/ — эталонные входы и выходы
data/decision/     модель выбора конфигурации;  data/examples/ — три пары из задания
experiments/       скрипты экспериментов 1–4
наборы входных и выходных файлов/   вход и выход экспериментов 1–6 (журналы ответов моделей)
docs/uml/          UML-диаграммы
wheels/            pytest для установки без интернета
```

Источник метода: Zhu W., Yoshida N., Choi E., Matsubara Y., Takada H. An Empirical Study of LLM-Based
Code Clone Detection. arXiv:2511.01176, 2025. Данные авторов: Zenodo, запись 15019503.
