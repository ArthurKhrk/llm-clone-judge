# llm-clone-judge — судья на основе языковой модели для поиска клонов и списывания в коде

Практическое задание 1.6 по дисциплине «Методы принятия решений»: «Исследование и прототипирование
алгоритмов выявления клонов и заимствований в программном коде с использованием LLM-судей на основе
статьи Zhu W. и др. 2025 года». Выполнил А. У. Хайретдинов, гр. 5140203/50102, СПбПУ;
руководитель — ст. преп. В. А. Пархоменко.

Программа получает пару фрагментов кода (Java, C, C++, Python) и выдаёт вердикт «клон / не клон»,
лексическую схожесть и обоснование. Очевидные пары решает лексическая схожесть по Левенштейну,
остальные — языковая модель. Отдельная команда выбирает конфигурацию судьи по нескольким
критериям (множество Парето).

Эксперименты проведены на наборе ConPlag (Slobodkin, Sadovnikov, 2023; Zenodo 7332790) — реальные
пары решений олимпиадных задач на Java со списыванием и без. Главный результат: промпты
статьи, рассчитанные на клоны, заставляют модели называть списанными почти все пары; детектор по
одной схожести превосходит только короткий промпт P0 у Mistral 7B (F1 0,765 против 0,675).
Рекомендуемая конфигурация: Mistral 7B, промпт P0, T = 0, один вызов на пару, двухэтапная схема
с порогами 0,3 и 0,7.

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
Ожидается `66 passed, 1 skipped` (пропущенный тест обращается к живой модели и включается
переменной окружения `OLLAMA_MODEL`).

Все проверки сразу — тесты, эталонные входы и выходы, сверка со статьёй, лексический анализ
ConPlag, выбор конфигурации и пересчёт экспериментов по сохранённым ответам моделей (видеокарта и интернет не нужны):

```bat
python classroom_check.py
```
Последняя строка вывода — `ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ`. В Windows то же самое делает двойной щелчок по `run_check.bat`.

## 3. Иллюстративный пример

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

## 5. Данные ConPlag и выбор конфигурации судьи

Выборка из ConPlag (160 пар: по 80 списанных и независимых, в двух версиях — сырой и без шаблонного
кода; 32 пары для опыта с согласованностью) лежит в `data/conplag_*.jsonl`. Её и таблицу схожести
всех 911 пар воспроизводит скрипт (архив `conplag.zip` — в папке наборов, эксперимент 2):

```bat
python experiments/make_conplag_sample.py <папка, куда распакован conplag.zip>
python experiments/conplag_lexical.py --out results/lexical_conplag
```

Модель выбора — 252 конфигурации (2 модели × 6 промптов × 21 вариант порогов) и 3 критерия
(F-мера на сырой версии и без шаблонного кода — больше лучше, доля пар для модели — меньше лучше) —
записана в `data/decision/` в формате XML DecisionModel и JSON:

```bat
python -m llm_clone_judge pareto data/decision/judge_configs.xml --out p.json --constraint "f1_raw>=0.765" --constraint "f1_clean>=0.798" --order llm_share,f1_raw,f1_clean --check data/decision/expected_pareto.json
```
Результат: 9 недоминируемых конфигураций из 252, выбор `Mistral_P0_2st_0.3_0.7`.

## 6. Живая модель (необязательно)

```bat
ollama pull mistral:7b
python -m llm_clone_judge judge data/illustrative/A.py data/illustrative/C.py --model ollama:mistral:7b --prompt P0 --temperature 0 --repeats 1 --two-stage --low 0.3 --high 0.7
```
На компьютере без видеокарты модель на 7 млрд параметров отвечает десятки секунд.
Полные прогоны (6400 вызовов) выполнены на Kaggle ноутбуком `kaggle_llm_clone_judge.ipynb`;
их журналы лежат в папке `наборы входных и выходных файлов`.

## Структура

```
llm_clone_judge/   пакет: normalize (лексемы), similarity (расстояние Левенштейна),
                   prompts (промпты P0–P3 авторов и собственные P4–P5), connectors (Ollama, OpenAI-совместимый, заглушка),
                   discriminator (ответ -> голос), judge (голосование), two_stage (двухэтапная схема),
                   metrics, datasets (CSV/JSON/JSONL), runner, batch, pareto, cli
tests/             66 тестов; test_illustrative.py — иллюстративный пример по шагам
data/illustrative/ иллюстративный пример;  data/reference/ — эталонные входы и выходы
data/conplag_*    выборка из ConPlag;  data/decision/ — модель выбора;  data/examples/ — три пары из задания
experiments/       скрипты экспериментов 1–5 и 7
наборы входных и выходных файлов/   вход и выход экспериментов 1–7 (журналы ответов моделей)
docs/uml/          UML-диаграммы
wheels/            pytest для установки без интернета
```

## Лицензия

Исходный код распространяется по лицензии MIT (файл [`LICENSE`](LICENSE)).

Исходные данные, взятые из чужих репозиториев, этой лицензией **не покрываются**: на них
сохраняется та же лицензия, которая указана их авторами в первоисточнике:

| Данные в репозитории | Первоисточник |
|---|---|
| `data/conplag_*.jsonl`, `data/conplag_all_lexical.csv`, входы экспериментов 2–5 и 7 (выборка и производные из ConPlag) | ConPlag: Zenodo, запись 7332790 — https://zenodo.org/records/7332790 ; статья: Slobodkin E., Sadovnikov A. arXiv:2303.10763 |
| входы эксперимента 1 (пары и ответы моделей из архива авторов, в том числе из наборов CodeNet и BigCloneBench) | LLM4CCD: Zenodo, запись 15019503 — https://zenodo.org/records/15019503 ; статья: Zhu W. и др. arXiv:2511.01176 |
| тексты промптов P0–P3 | Zhu W. и др. arXiv:2511.01176 и указанные в ней первоисточники промптов |
| пакеты в папке `wheels/` | лицензии соответствующих пакетов (указаны в метаданных каждого пакета) |

Иллюстративный пример (`data/illustrative/`), промпты P4–P5 и все результаты экспериментов
получены авторами репозитория.

## Участники

Анализ материалов, реализация прототипа, эксперименты, написание публикации — Хайретдинов А.У., Пархоменко В.А.

Постановка цели, задач и гипотез исследований, сбор материалов (источников, кода), руководство — Пархоменко В.А.

---

## Источники

1. Zhu W., Yoshida N., Choi E., Matsubara Y., Takada H. An Empirical Study of LLM-Based Code Clone
   Detection. arXiv:2511.01176, 2025. Данные авторов: Zenodo, запись 15019503.
2. Slobodkin E., Sadovnikov A. Towards a Dataset of Programming Contest Plagiarism in Java.
   arXiv:2303.10763, 2023. Набор ConPlag: Zenodo, запись 7332790.
