"""Прототип модуля «LLM-судья» для выявления клонов и заимствований в коде.

Программный API:
    from llm_clone_judge import LLMJudge, OllamaClient
    judge = LLMJudge(OllamaClient("mistral:7b"), prompt_id="P2")
    v = judge.judge(code1, code2, language="java")
    v.is_clone, v.lexical_similarity, v.rationale
"""
from .connectors import LLMClient, MockClient, OllamaClient, OpenAIClient, make_client
from .datasets import CodePair, load_pairs
from .discriminator import parse_answer, parse_verdict
from .judge import LLMJudge, Verdict
from .similarity import lexical_similarity, similarity_bin
from .two_stage import TwoStageDetector

__all__ = [
    "LLMClient", "MockClient", "OllamaClient", "OpenAIClient", "make_client", "CodePair", "load_pairs",
    "parse_answer", "parse_verdict", "LLMJudge", "Verdict", "lexical_similarity", "similarity_bin",
    "TwoStageDetector",
]
__version__ = "0.1.0"
