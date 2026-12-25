"""Шаблоны промптов: P0–P3 (Zhu et al., 2025, табл. 2) в точности как у авторов и собственные P4–P5.

Соответствие номерам из архива авторов (Zenodo 15019503, LLM4CCD/prompt.json и batchFiles):
  P0 <- prompt0 (Khajezade et al., ICPC 2024);
  P1 <- prompt3 (Dou et al.: подробное рассуждение — «Reasoning»);
  P2 <- prompt4 (Dou et al.: оценка 0–10, тип клона, рассуждение — «Integrated»);
Соответствие P1/P2 подтверждено пересчётом F1 по сырым ответам авторов (совпадение с табл. 3 статьи).
  P3 <- prompt7 (Dou et al.: сначала наиболее похожие строки — «Similar Line»).
Код вставляется так же, как у авторов: «code1:\\n{<код>}\\ncode2:\\n{<код>}».

P4 и P5 — собственные шаблоны этой работы для поиска списывания (набор ConPlag).
Шаблоны авторов спрашивают, являются ли фрагменты клонами, то есть делают ли они одно и то же.
Два решения одной олимпиадной задачи по этому определению почти всегда клоны, даже написанные
независимо. P4 и P5 спрашивают другое: списано ли одно решение с другого. Они прямо говорят модели,
что общий алгоритм задачи и личный шаблонный код участника сами по себе списыванием не считаются.
  P4 — короткий вопрос без объяснения (по образцу P0: код, затем вопрос);
  P5 — то же с кратким рассуждением; ответ в последней строке вида «Answer: yes» / «Answer: no».

Если существует data/prompts_authors.json (его создаёт experiments/convert_authors.py,
извлекая шаблоны прямо из batch-файлов авторов), шаблоны берутся из него.
"""
# ^ Строка документации модуля. Промпт — это текст-задание, который мы отправляем
#   языковой модели. Здесь хранятся четыре варианта задания (P0–P3) из статьи,
#   а в них есть «места» для двух фрагментов кода, которые надо сравнить.

# Разрешает писать подсказки типов вроде Dict[str, ...] без ошибок в старых версиях Python 3.
from __future__ import annotations

# Модуль json — чтение файла с шаблонами авторов (data/prompts_authors.json), если он есть.
import json
# Модуль os — нужен, чтобы прочитать переменную окружения LLM_JUDGE_PROMPTS.
import os
# dataclass — короткое описание класса-«контейнера» с полями.
from dataclasses import dataclass
# Path — удобная работа с путями к файлам (склейка папок, проверка существования).
from pathlib import Path
# Dict — подсказка типа «словарь» (ключ -> значение); на работу не влияет.
from typing import Dict

# Две «метки-заглушки». В шаблоне промпта на их места потом подставится настоящий код.
C1, C2 = "<<CODE1>>", "<<CODE2>>"
# Общий кусок всех промптов — как у авторов: «code1:», перевод строки, код в фигурных
# скобках, затем то же для code2. Получается: "code1:\n{<<CODE1>>}\ncode2:\n{<<CODE2>>}".
_CODE = "code1:\n{" + C1 + "}\ncode2:\n{" + C2 + "}"
# Какой номер промпта в архиве авторов соответствует нашему имени (P1 у нас = prompt3 у них и т. д.).
# Этим словарём пользуется experiments/convert_authors.py, когда достаёт тексты промптов из архива авторов.
AUTHOR_IDS = {"P0": 0, "P1": 3, "P2": 4, "P3": 7}


# frozen=True — объект после создания нельзя изменить (шаблон защищён от случайной порчи).
@dataclass(frozen=True)
# Класс «шаблон промпта»: имя, текст с метками, ссылка на источник.
class PromptTemplate:
    # Идентификатор промпта: "P0", "P1", "P2" или "P3".
    pid: str
    # Сам текст шаблона, внутри которого есть метки <<CODE1>> и <<CODE2>>.
    template: str
    # Откуда взят шаблон (ссылка на статью), чтобы было видно в отчётах.
    source: str
    # Флаг «текст в точности как у авторов» (по умолчанию да).
    exact: bool = True

    # Подставить два фрагмента кода в шаблон и получить готовый текст для модели.
    # Язык программирования не нужен: промпты авторов его не называют.
    def render(self, code1: str, code2: str) -> str:
        # Режем шаблон по первой метке <<CODE1>>: pre — текст до неё, rest — всё после.
        pre, rest = self.template.split(C1, 1)
        # Режем остаток по метке <<CODE2>>: mid — текст между метками, post — текст после.
        mid, post = rest.split(C2, 1)
        # Склеиваем: начало + код1 + середина + код2 + конец. Делаем так, а не через
        # .format(), потому что в коде часто есть фигурные скобки { }, и format бы сломался.
        return pre + code1 + mid + code2 + post


# Встроенные тексты промптов. Ключ — имя промпта, значение — пара (текст шаблона, источник).
# Тексты на английском и с опечатками («informations») ровно как у авторов — менять нельзя,
# иначе результаты не будут сравнимы со статьёй.
_DEFAULTS = {
    # P0: сначала два фрагмента кода, затем вопрос «решают ли они одну и ту же задачу
    # с одинаковыми входами и выходами? Ответь yes или no без объяснений».
    "P0": (_CODE + "\nDo code 1 and code 2 solve identical problems with the same inputs and outputs ? "
                   "answer with yes or no and no explanation.", "Khajezade et al., 2024 (prompt0)"),  # конец текста P0 и источник
    # P2 («Integrated»): проанализировать схожесть, дать оценку 0–10, назвать тип клона,
    # подробно рассуждать — и при этом «выводить только yes или no» (противоречие есть
    # в оригинале у авторов). Код идёт в конце, после двух переводов строки.
    "P2": ("Please analyze the following two code snippets to assess their similarity and determine if they "
           "are code clones. Provide a similarity score between 0 and 10, where a higher score indicates more "  # продолжение P2: «…являются ли они клонами; дай оценку 0–10…»
           "similarity. Additionally, identify the type of code clone they represent and present a detailed "  # продолжение P2: «…назови тип клона и подробно рассуждай…»
           "reasoning process for detecting code clones. The response should be ‘yes’ or ‘no’. "  # продолжение P2: «…ответ должен быть yes или no»
           "ONLY output 'yes' or 'no' and do not output any other informations.\n\n" + _CODE + "\n",  # конец P2: «выведи только yes/no», затем код и перевод строки
           "Dou et al., 2023 (prompt4, Integrated)"),  # вторая часть пары — источник
    # P1 («Reasoning»): подробно порассуждать, клоны ли это, и ответить yes/no.
    "P1": ("Please provide a detailed reasoning process for detecting code clones in the following two code "
           "snippets. Based on your analysis, respond with ‘yes’ if the code snippets are clones or "  # продолжение P1: «…ответь yes, если клоны,…»
           "‘no’ if they are not. Only output 'yes' or 'no' and do not output any other informations. \n"  # продолжение P1: «…no, если нет; выведи только yes/no»
           + _CODE + "\n", "Dou et al., 2023 (prompt3, Reasoning)"),  # код в конце; второй элемент пары — источник
    # P3 («Similar Line»): сначала перечислить наиболее похожие строки, потом на этой
    # основе ответить yes/no.
    "P3": ("Please analyze the following two code snippets for code clone detection. You should first report "
           "which lines of code are more similar. Then based on the report, please answer whether these two "  # продолжение P3: «…какие строки похожи; затем ответь…»
           "codes are a clone pair. The response should be ‘yes’ or ‘no’. ONLY output 'yes' "  # продолжение P3: «…клоны ли это; ответ yes или no…»
           "or 'no' and do not output any other informations. \n" + _CODE + "\n",  # конец P3: затем код и перевод строки
           "Dou et al., 2023 (prompt7, Similar Line)"),  # источник для P3
    # P4 — собственный шаблон: вступление о том, что не считается списыванием, затем код и короткий вопрос.
    "P4": ("The following two programs are solutions to the same programming problem. Solutions to the same "
           "problem are often similar simply because they implement the same standard algorithm, and programmers "  # продолжение: «…похожи, потому что реализуют один стандартный алгоритм,…»
           "often reuse their own template code (input/output helpers, utility functions); neither of these "  # продолжение: «…и вставляют свой шаблонный код; ни то, ни другое…»
           "alone means plagiarism.\n" + _CODE + "\nWas one program copied from the other, possibly with "  # продолжение: «…само по себе не плагиат»; код; вопрос «списана ли одна программа с другой…»
           "renamed variables, reordered or reformatted code, or added unused code? "  # продолжение вопроса: «…с переименованием, перестановкой, форматированием, лишним кодом?»
           "answer with yes or no and no explanation.",  # «ответь yes или no без объяснений» — как в P0
           "собственный шаблон этой работы (списывание, короткий ответ)"),  # источник для P4
    # P5 — собственный шаблон: то же вступление, код, затем краткое сравнение и ответ в последней строке.
    "P5": ("The following two programs are solutions to the same programming problem. Solutions to the same "
           "problem are often similar simply because they implement the same standard algorithm, and programmers "  # то же вступление, что в P4
           "often reuse their own template code (input/output helpers, utility functions); neither of these "  # продолжение вступления
           "alone means plagiarism.\n" + _CODE + "\nFirst, briefly compare the parts of the programs that "  # код; «сначала кратко сравни части программ, которые…»
           "solve the problem, ignoring template code: are the specific implementation choices (structure, "  # «…решают задачу, без шаблонного кода: совпадают ли конкретные решения (структура,…»
           "order of steps, unusual details) the same? Then decide whether one program was copied from the "  # «…порядок шагов, необычные детали)? Затем реши, списана ли одна программа…»
           "other. End your response with a single line of the form 'Answer: yes' or 'Answer: no'.",  # «…закончи ответ строкой 'Answer: yes' или 'Answer: no'»
           "собственный шаблон этой работы (списывание, рассуждение)"),  # источник для P5
}  # конец словаря _DEFAULTS


# Функция собирает итоговый набор промптов: встроенные + (если есть) точные тексты из файла авторов.
def _load() -> Dict[str, PromptTemplate]:
    # Для каждой пары (текст, источник) из _DEFAULTS создаём объект PromptTemplate.
    prompts = {k: PromptTemplate(k, t, s, exact=k in AUTHOR_IDS) for k, (t, s) in _DEFAULTS.items()}
    # Путь к файлу с шаблонами авторов: берём из переменной окружения LLM_JUDGE_PROMPTS,
    # а если её нет — data/prompts_authors.json в корне проекта (parents[1] — папка
    # на уровень выше папки llm_clone_judge).
    path = Path(os.environ.get("LLM_JUDGE_PROMPTS", Path(__file__).resolve().parents[1] / "data" / "prompts_authors.json"))
    # Если такой файл действительно существует (в текущей поставке его нет — работают встроенные тексты) —
    if path.exists():
        # — читаем его как JSON-словарь {"P0": "текст", ...} и перебираем пары имя/текст.
        for k, t in json.loads(path.read_text(encoding="utf-8")).items():
            # Заменяем шаблон, только если такое имя нам известно и в тексте есть обе метки для кода.
            if k in prompts and C1 in t and C2 in t:
                # Новый шаблон из файла; к источнику дописываем пометку, откуда он взят.
                prompts[k] = PromptTemplate(k, t, prompts[k].source + ", из batch-файлов авторов")
    # Возвращаем готовый словарь {"P0": PromptTemplate, ...}.
    return prompts


# Загружаем промпты один раз — при первом импорте модуля — и храним в общем словаре PROMPTS.
PROMPTS: Dict[str, PromptTemplate] = _load()


# Удобная функция «дай готовый текст промпта по его имени и двум фрагментам кода».
def build_prompt(pid: str, code1: str, code2: str) -> str:
    # Пробуем найти шаблон (имя приводим к верхнему регистру: "p2" -> "P2") и подставить код.
    try:
        # Возвращаем готовый текст для отправки модели.
        return PROMPTS[pid.upper()].render(code1, code2)
    # Если такого имени нет в словаре —
    except KeyError as e:
        # — выдаём понятную ошибку со списком доступных имён (from e сохраняет исходную причину).
        raise ValueError(f"Неизвестный промпт {pid!r}; доступны {sorted(PROMPTS)}") from e
