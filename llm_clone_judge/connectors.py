"""Коннекторы к LLM: локальная Ollama, OpenAI-совместимый API и заглушка для тестов.

Используется только стандартная библиотека (urllib), чтобы модуль можно было
встроить в IntraGuard без лишних зависимостей.
"""
# ^ Описание модуля. «Коннектор» — это посредник между нашей программой и языковой моделью:
#   он отправляет модели текст запроса (промпт) и возвращает её ответ.
#   Три варианта: Ollama (модель крутится у себя на компьютере), OpenAI (модель в облаке, по ключу)
#   и Mock (заглушка-«актёр», которая отвечает заранее заданным текстом — для тестов без интернета).

# Разрешает подсказки типов вроде Dict[str, str] без ошибок в старых версиях Python.
from __future__ import annotations

# json — перевод словарей Python в текст JSON и обратно (так общаются с API моделей).
import json
# os — доступ к переменным окружения (там хранятся адрес Ollama и ключ OpenAI).
import os
# time — замер времени ответа и паузы между повторными попытками.
import time
# urllib.error — классы ошибок сети (сервер недоступен, нет соединения и т. п.).
import urllib.error
# urllib.request — отправка HTTP-запросов встроенными средствами Python, без сторонних библиотек.
import urllib.request
# dataclass — короткое описание «записи с полями»; field — настройка значения поля по умолчанию.
from dataclasses import dataclass, field
# Подсказки типов: Callable — функция, Dict — словарь, List — список, Optional — «значение или None».
from typing import Callable, Dict, List, Optional


# Своя ошибка «модель не ответила». Наследуется от RuntimeError (ошибка во время работы программы).
class LLMError(RuntimeError):
    # Тело пустое: новый класс нужен только ради имени, чтобы такие ошибки можно было ловить отдельно.
    pass


# @dataclass сам создаёт конструктор LLMResponse(text, model, latency_s, raw).
@dataclass
# Ответ модели в едином виде — неважно, от Ollama, OpenAI или заглушки.
class LLMResponse:
    # Текст, который написала модель.
    text: str
    # Имя модели, например "ollama:mistral:7b".
    model: str
    # Сколько секунд ждали ответа (задержка, latency).
    latency_s: float
    # «Сырой» ответ сервера целиком (словарь). По умолчанию — новый пустой словарь для каждого ответа.
    raw: Dict = field(default_factory=dict)


# Базовый класс (общий шаблон) для всех коннекторов. Остальные классы «наследуют» его и заполняют детали.
class LLMClient:
    """Базовый интерфейс: generate(prompt, temperature) -> LLMResponse."""

    # Короткое имя клиента; у наследников заменяется на "ollama:...", "openai:..." или "mock".
    name: str = "base"

    # Главный метод: отправить промпт и получить ответ. temperature — степень «случайности» ответа (по умолчанию 0.3).
    # Пометка pragma: no cover говорит инструменту подсчёта покрытия тестами не учитывать эту строку.
    def generate(self, prompt: str, temperature: Optional[float] = 0.3) -> LLMResponse:  # pragma: no cover
        # В базовом классе метод не реализован — каждый наследник обязан написать свой.
        raise NotImplementedError

    # @property — метод можно читать как обычное поле: client.max_temperature (без скобок).
    @property
    # Максимально допустимая температура для этой модели (нужна в эксперименте RQ2 со значением 'max').
    def max_temperature(self) -> float:
        # По умолчанию 1.0 (так у большинства моделей в статье).
        return 1.0


# Вспомогательная функция: отправить POST-запрос с JSON и получить JSON-ответ. Подчёркивание в имени = «для внутреннего использования».
# retries — сколько раз пробовать, если сеть подвела (по умолчанию 3).
def _post_json(url: str, payload: Dict, headers: Dict[str, str], timeout: float, retries: int = 3) -> Dict:
    # Превращаем словарь в JSON-текст, а текст — в байты (по сети передаются байты).
    data = json.dumps(payload).encode("utf-8")
    # Здесь запомним последнюю ошибку, чтобы показать её, если все попытки провалятся.
    last: Optional[Exception] = None
    # Делаем до retries попыток; attempt = 0, 1, 2, ...
    for attempt in range(retries):
        # Собираем запрос: адрес, тело и заголовки. Content-Type говорит серверу, что внутри JSON; **headers добавляет остальные (например, ключ).
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json", **headers})
        # Пробуем отправить; если что-то сломается — перейдём в except.
        try:
            # Отправляем запрос и ждём ответ не дольше timeout секунд. with сам закроет соединение.
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                # Читаем байты ответа, переводим в текст, а текст JSON — в словарь, и сразу возвращаем.
                return json.loads(resp.read().decode("utf-8"))
        # Ловим три вида сбоев: ошибка сети, истекло время, сервер прислал не-JSON.
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
            # Запоминаем ошибку.
            last = e
            # Ждём перед новой попыткой: 1, 2, 4 секунды... (каждый раз вдвое дольше — даём серверу «отдышаться»).
            time.sleep(2 ** attempt)
    # Все попытки неудачны — сообщаем об ошибке со ссылкой на адрес и последнюю причину.
    raise LLMError(f"Запрос к {url} не выполнен: {last}")


# Коннектор к Ollama — программе, которая запускает открытые модели (Llama, Mistral) прямо на вашем компьютере.
class OllamaClient(LLMClient):
    """Локальная модель через Ollama (http://localhost:11434), напр. 'llama3.1:8b', 'mistral:7b'."""

    # Конструктор: имя модели, адрес сервера Ollama, лимит ожидания (300 с) и размер «окна» контекста модели.
    def __init__(self, model: str, host: str = None, timeout: float = 300.0, num_ctx: int = 8192):
        # Запоминаем имя модели, например "mistral:7b".
        self.model = model
        # Адрес: явно переданный, или из переменной окружения OLLAMA_HOST, или стандартный localhost:11434. Убираем «/» в конце.
        self.host = (host or os.environ.get("OLLAMA_HOST", "http://localhost:11434")).rstrip("/")
        # Сколько секунд ждать ответа (локальные модели на слабом ноутбуке думают долго).
        self.timeout = timeout
        # num_ctx — сколько токенов текста модель «видит» за раз (8192 хватает на промпт с двумя фрагментами кода).
        self.num_ctx = num_ctx
        # Имя клиента для отчётов: "ollama:mistral:7b".
        self.name = f"ollama:{model}"

    # Читается как поле: client.max_temperature.
    @property
    # Своя версия максимальной температуры для Ollama-моделей.
    def max_temperature(self) -> float:
        # В статье максимальная температура для Llama 3.1 — 2, для остальных — 1
        # Если в имени модели есть "llama" — 2.0, иначе 1.0.
        return 2.0 if "llama" in self.model.lower() else 1.0

    # Отправить промпт в Ollama и вернуть ответ.
    def generate(self, prompt: str, temperature: Optional[float] = 0.3) -> LLMResponse:
        # Настройки генерации: начинаем с размера контекста.
        options = {"num_ctx": self.num_ctx}
        # Если температура задана (не None) —
        if temperature is not None:
            # добавляем её в настройки; иначе модель возьмёт свою температуру по умолчанию.
            options["temperature"] = temperature
        # Засекаем время начала (perf_counter — точный секундомер).
        t0 = time.perf_counter()
        # Отправляем запрос в Ollama через вспомогательную функцию.
        raw = _post_json(
            # Адрес метода генерации текста у Ollama.
            f"{self.host}/api/generate",
            # Тело запроса: модель, промпт, stream=False (ответ целиком, а не по кусочкам), настройки.
            {"model": self.model, "prompt": prompt, "stream": False, "options": options},
            # Дополнительных заголовков нет (локальной Ollama ключ не нужен).
            {},
            # Лимит ожидания.
            self.timeout,
        )  # конец вызова _post_json
        # Текст ответа лежит в поле "response"; считаем задержку = сейчас − t0; упаковываем всё в LLMResponse.
        return LLMResponse(raw.get("response", ""), self.name, time.perf_counter() - t0, raw)


# Коннектор к облачным моделям OpenAI (или любому сервису с таким же форматом запросов).
# Строки описания ниже: ключ берётся из переменной OPENAI_API_KEY; адрес сервиса можно подменить;
# «рассуждающим» моделям o1/o3 температуру не передаём — они её не принимают (так же сделано в статье).
class OpenAIClient(LLMClient):
    """OpenAI-совместимый Chat Completions API (gpt-4o-mini, o3-mini и др.).

    Ключ берётся из OPENAI_API_KEY; base_url можно заменить на совместимый шлюз.
    Для reasoning-моделей (o1/o3) температура не передаётся — как в статье.
    """

    # Конструктор: имя модели, ключ доступа, адрес сервиса и лимит ожидания (120 с).
    def __init__(self, model: str, api_key: str = None, base_url: str = None, timeout: float = 120.0):
        # Запоминаем имя модели, например "gpt-4o-mini".
        self.model = model
        # Ключ: переданный явно или из переменной окружения OPENAI_API_KEY.
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        # Если ключа нет нигде —
        if not self.api_key:
            # сразу останавливаемся с понятной ошибкой (без ключа облако не ответит).
            raise LLMError("Не задан OPENAI_API_KEY")
        # Адрес сервиса: переданный, или из OPENAI_BASE_URL, или официальный адрес OpenAI. Убираем «/» в конце.
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        # Лимит ожидания ответа в секундах.
        self.timeout = timeout
        # Имя клиента для отчётов: "openai:gpt-4o-mini".
        self.name = f"openai:{model}"

    # Читается как поле: client.is_reasoning.
    @property
    # Это «рассуждающая» модель (o1, o3, o4)? У них нельзя менять температуру.
    def is_reasoning(self) -> bool:
        # True, если имя модели начинается с "o1", "o3" или "o4".
        return self.model.lower().startswith(("o1", "o3", "o4"))

    # Отправить промпт в OpenAI и вернуть ответ.
    def generate(self, prompt: str, temperature: Optional[float] = 0.3) -> LLMResponse:
        # Тело запроса в формате «чата»: одна реплика от пользователя (role=user) с нашим промптом.
        payload = {"model": self.model, "messages": [{"role": "user", "content": prompt}]}
        # Температуру добавляем, только если она задана и модель не «рассуждающая».
        if temperature is not None and not self.is_reasoning:
            # Кладём температуру в тело запроса.
            payload["temperature"] = temperature
        # Засекаем время начала.
        t0 = time.perf_counter()
        # Отправляем запрос.
        raw = _post_json(
            # Адрес метода чата и само тело запроса.
            f"{self.base_url}/chat/completions", payload,
            # Заголовок с ключом доступа (формат Bearer <ключ>) и лимит ожидания.
            {"Authorization": f"Bearer {self.api_key}"}, self.timeout,
        )  # конец вызова _post_json
        # Пробуем достать текст ответа из вложенной структуры.
        try:
            # Путь к тексту: первый вариант ответа -> сообщение -> содержимое. Если там None — берём пустую строку.
            text = raw["choices"][0]["message"]["content"] or ""
        # Если нужного ключа или элемента нет — ответ пришёл в неожиданном виде.
        except (KeyError, IndexError) as e:
            # Сообщаем об ошибке и показываем, что прислал сервер (from e сохраняет исходную причину).
            raise LLMError(f"Неожиданный ответ API: {raw}") from e
        # Упаковываем текст, имя, задержку и сырой ответ в LLMResponse.
        return LLMResponse(text, self.name, time.perf_counter() - t0, raw)


# Заглушка вместо настоящей модели: ничего не отправляет в сеть, отвечает заранее заданным текстом.
class MockClient(LLMClient):
    """Заглушка: ответы по сценарию или по функции. Нужна для модульных тестов и отладки конвейера."""

    # Конструктор. responder — функция, которая придумывает ответ по (промпт, температура, номер вызова);
    # script — готовый список ответов по порядку; name — имя заглушки.
    def __init__(self, responder: Callable[[str, Optional[float], int], str] = None,
                 script: List[str] = None, name: str = "mock"):
        # Запоминаем функцию-«ответчик» (может быть None).
        self.responder = responder
        # Копия списка ответов (или пустой список, если не задан), чтобы не портить чужой список.
        self.script = list(script or [])
        # Сюда записываем все полученные промпты — тесты потом проверяют, что именно отправлялось.
        self.calls: List[str] = []
        # Имя заглушки для отчётов.
        self.name = name

    # «Ответить» на промпт.
    def generate(self, prompt: str, temperature: Optional[float] = 0.3) -> LLMResponse:
        # Запоминаем промпт.
        self.calls.append(prompt)
        # Если в сценарии ещё остались ответы —
        if self.script:
            # берём первый и удаляем его из списка (следующий вызов получит следующий).
            text = self.script.pop(0)
        # Иначе, если задана функция-ответчик —
        elif self.responder:
            # спрашиваем ответ у неё (передаём промпт, температуру и номер вызова).
            text = self.responder(prompt, temperature, len(self.calls))
        # Если нет ни сценария, ни функции —
        else:
            # всегда отвечаем «No» («не клон»).
            text = "No"
        # Возвращаем ответ с нулевой задержкой (заглушка отвечает мгновенно).
        return LLMResponse(text, self.name, 0.0)


# «Фабрика»: по короткой строке-описанию создаёт нужный коннектор. Так в командной строке достаточно написать --model ollama:mistral:7b.
def make_client(spec: str) -> LLMClient:
    """Фабрика по строке 'ollama:mistral:7b', 'openai:gpt-4o-mini', 'mock'."""
    # Делим строку по ПЕРВОМУ двоеточию: "ollama:mistral:7b" -> kind="ollama", model="mistral:7b".
    kind, _, model = spec.partition(":")
    # Тип приводим к нижнему регистру, чтобы "Ollama" и "ollama" считались одинаковыми.
    kind = kind.lower()
    # Если просят Ollama —
    if kind == "ollama":
        # создаём клиента Ollama; если модель не указана — берём mistral:7b.
        return OllamaClient(model or "mistral:7b")
    # Если просят OpenAI —
    if kind == "openai":
        # создаём клиента OpenAI; модель по умолчанию — gpt-4o-mini.
        return OpenAIClient(model or "gpt-4o-mini")
    # Если просят заглушку —
    if kind == "mock":
        # создаём заглушку (без сценария она всегда отвечает «No»).
        return MockClient()
    # Неизвестный тип — понятная ошибка.
    raise ValueError(f"Неизвестный тип коннектора: {spec}")
