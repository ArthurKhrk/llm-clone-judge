"""Коннекторы к LLM: локальная Ollama, OpenAI-совместимый API и заглушка для тестов.

Используется только стандартная библиотека (urllib), чтобы модуль можно было
встроить в IntraGuard без лишних зависимостей.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional


class LLMError(RuntimeError):
    pass


@dataclass
class LLMResponse:
    text: str
    model: str
    latency_s: float
    raw: Dict = field(default_factory=dict)


class LLMClient:
    """Базовый интерфейс: generate(prompt, temperature) -> LLMResponse."""

    name: str = "base"

    def generate(self, prompt: str, temperature: Optional[float] = 0.3) -> LLMResponse:  # pragma: no cover
        raise NotImplementedError

    @property
    def max_temperature(self) -> float:
        return 1.0


def _post_json(url: str, payload: Dict, headers: Dict[str, str], timeout: float, retries: int = 3) -> Dict:
    data = json.dumps(payload).encode("utf-8")
    last: Optional[Exception] = None
    for attempt in range(retries):
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json", **headers})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
            last = e
            time.sleep(2 ** attempt)
    raise LLMError(f"Запрос к {url} не выполнен: {last}")


class OllamaClient(LLMClient):
    """Локальная модель через Ollama (http://localhost:11434), напр. 'llama3.1:8b', 'mistral:7b'."""

    def __init__(self, model: str, host: str = None, timeout: float = 300.0, num_ctx: int = 8192):
        self.model = model
        self.host = (host or os.environ.get("OLLAMA_HOST", "http://localhost:11434")).rstrip("/")
        self.timeout = timeout
        self.num_ctx = num_ctx
        self.name = f"ollama:{model}"

    @property
    def max_temperature(self) -> float:
        # В статье максимальная температура для Llama 3.1 — 2, для остальных — 1
        return 2.0 if "llama" in self.model.lower() else 1.0

    def generate(self, prompt: str, temperature: Optional[float] = 0.3) -> LLMResponse:
        options = {"num_ctx": self.num_ctx}
        if temperature is not None:
            options["temperature"] = temperature
        t0 = time.perf_counter()
        raw = _post_json(
            f"{self.host}/api/generate",
            {"model": self.model, "prompt": prompt, "stream": False, "options": options},
            {},
            self.timeout,
        )
        return LLMResponse(raw.get("response", ""), self.name, time.perf_counter() - t0, raw)


class OpenAIClient(LLMClient):
    """OpenAI-совместимый Chat Completions API (gpt-4o-mini, o3-mini и др.).

    Ключ берётся из OPENAI_API_KEY; base_url можно заменить на совместимый шлюз.
    Для reasoning-моделей (o1/o3) температура не передаётся — как в статье.
    """

    def __init__(self, model: str, api_key: str = None, base_url: str = None, timeout: float = 120.0):
        self.model = model
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        if not self.api_key:
            raise LLMError("Не задан OPENAI_API_KEY")
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.timeout = timeout
        self.name = f"openai:{model}"

    @property
    def is_reasoning(self) -> bool:
        return self.model.lower().startswith(("o1", "o3", "o4"))

    def generate(self, prompt: str, temperature: Optional[float] = 0.3) -> LLMResponse:
        payload = {"model": self.model, "messages": [{"role": "user", "content": prompt}]}
        if temperature is not None and not self.is_reasoning:
            payload["temperature"] = temperature
        t0 = time.perf_counter()
        raw = _post_json(
            f"{self.base_url}/chat/completions", payload,
            {"Authorization": f"Bearer {self.api_key}"}, self.timeout,
        )
        try:
            text = raw["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError) as e:
            raise LLMError(f"Неожиданный ответ API: {raw}") from e
        return LLMResponse(text, self.name, time.perf_counter() - t0, raw)


class MockClient(LLMClient):
    """Заглушка: ответы по сценарию или по функции. Нужна для модульных тестов и отладки конвейера."""

    def __init__(self, responder: Callable[[str, Optional[float], int], str] = None,
                 script: List[str] = None, name: str = "mock"):
        self.responder = responder
        self.script = list(script or [])
        self.calls: List[str] = []
        self.name = name

    def generate(self, prompt: str, temperature: Optional[float] = 0.3) -> LLMResponse:
        self.calls.append(prompt)
        if self.script:
            text = self.script.pop(0)
        elif self.responder:
            text = self.responder(prompt, temperature, len(self.calls))
        else:
            text = "No"
        return LLMResponse(text, self.name, 0.0)


def make_client(spec: str) -> LLMClient:
    """Фабрика по строке 'ollama:mistral:7b', 'openai:gpt-4o-mini', 'mock'."""
    kind, _, model = spec.partition(":")
    kind = kind.lower()
    if kind == "ollama":
        return OllamaClient(model or "mistral:7b")
    if kind == "openai":
        return OpenAIClient(model or "gpt-4o-mini")
    if kind == "mock":
        return MockClient()
    raise ValueError(f"Неизвестный тип коннектора: {spec}")
