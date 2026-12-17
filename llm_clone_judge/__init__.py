"""Прототип модуля «LLM-судья» для выявления клонов и заимствований в коде.

Программный API:
    from llm_clone_judge import LLMJudge, OllamaClient
    judge = LLMJudge(OllamaClient("mistral:7b"), prompt_id="P2")
    v = judge.judge(code1, code2, language="java")
    v.is_clone, v.lexical_similarity, v.rationale
"""
# ^ Строка документации пакета: показывает, как пользоваться модулем из своей программы.
#   Файл __init__.py превращает папку llm_clone_judge в «пакет» Python и выполняется
#   первым при команде «import llm_clone_judge». Здесь собраны самые нужные классы и
#   функции из разных файлов, чтобы их можно было импортировать одной строкой.

# Из connectors.py берём «клиентов» — объекты, которые умеют отправить текст в языковую
# модель и получить ответ: базовый класс LLMClient, заглушку MockClient (для тестов без
# настоящей модели), OllamaClient (локальная модель через Ollama), OpenAIClient
# (OpenAI-совместимый сервер) и функцию make_client, создающую клиента по названию.
from .connectors import LLMClient, MockClient, OllamaClient, OpenAIClient, make_client
# Из datasets.py: CodePair — «пара фрагментов кода» с меткой, load_pairs — чтение пар из файла.
from .datasets import CodePair, load_pairs
# Из discriminator.py: функции, превращающие текстовый ответ модели в «да/нет».
from .discriminator import parse_answer, parse_verdict
# Из judge.py: главный класс LLMJudge (судья) и Verdict (результат проверки одной пары).
from .judge import LLMJudge, Verdict
# Из similarity.py: подсчёт лексической схожести двух фрагментов и её диапазон (например «[0.4,0.5)»).
from .similarity import lexical_similarity, similarity_bin
# Из two_stage.py: двухэтапный детектор (сначала дешёвый фильтр по схожести, потом LLM).
from .two_stage import TwoStageDetector

# __all__ — официальный список того, что пакет «показывает наружу».
# Он используется при «from llm_clone_judge import *» и подсказывает читателю публичный API.
__all__ = [
    # Клиенты моделей, пара кода и загрузка пар.
    "LLMClient", "MockClient", "OllamaClient", "OpenAIClient", "make_client", "CodePair", "load_pairs",
    # Разбор ответа, судья и его вердикт, функции схожести.
    "parse_answer", "parse_verdict", "LLMJudge", "Verdict", "lexical_similarity", "similarity_bin",
    # Двухэтапный детектор.
    "TwoStageDetector",
]  # конец списка __all__
# Номер версии пакета (по соглашению хранится в переменной __version__).
__version__ = "0.1.0"
