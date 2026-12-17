"""Алгоритм LLM-судьи для пары фрагментов кода.

1. Нормализация и расчёт лексической схожести (коэффициент Левенштейна).
2. Построение промпта Pk для пары.
3. n вызовов модели с температурой T.
4. Дискриминатор: каждый ответ -> True / False / None.
5. Агрегирование: большинство голосов среди распознанных ответов
   (при равенстве — правило tie_break; при отсутствии распознанных — None).
6. Вердикт + оценка схожести + краткое обоснование.
"""
# ^ Описание модуля: шесть шагов работы судьи.

# Разрешает подсказки типов в старых версиях Python.
from __future__ import annotations

# asdict — запись -> словарь; dataclass — описание записи; field — настройка поля.
from dataclasses import asdict, dataclass, field
# Подсказки типов: список и «значение или None».
from typing import List, Optional

# Общий интерфейс клиента модели (Ollama, OpenAI или заглушка для тестов).
from .connectors import LLMClient
# Дискриминатор: разбирает текст ответа модели и достаёт «да/нет».
from .discriminator import parse_answer
# Сборка текста запроса (промпта) P0–P3 для пары фрагментов.
from .prompts import build_prompt
# Лексическая схожесть пары фрагментов (similarity.py).
from .similarity import lexical_similarity


# @dataclass сам создаёт конструктор со всеми полями ниже.
@dataclass
# Вердикт судьи — всё, что мы знаем о решении по одной паре.
class Verdict:
    # Итог: True — клон, False — не клон, None — не удалось определить.
    is_clone: Optional[bool]
    # Лексическая схожесть пары (0..1).
    lexical_similarity: float
    # Средняя оценка схожести от модели (промпт P2 просит 0–10); None, если модель её не дала.
    llm_similarity: Optional[float]
    # Тип клона, который назвала модель (если назвала).
    clone_type: Optional[str]
    # Голоса всех повторов, например [True, None, True].
    votes: List[Optional[bool]]
    agreement: float  # доля голосов за итоговый вердикт среди распознанных
    # Текстовое обоснование решения.
    rationale: str
    # Какой промпт использовался (P0–P3).
    prompt_id: str
    # Имя модели.
    model: str
    # Суммарное время ответов модели в секундах.
    latency_s: float
    # Исходные тексты ответов модели; по умолчанию пустой список (field нужен, чтобы список не был общим у всех).
    responses: List[str] = field(default_factory=list)
    source: str = "llm"  # 'llm' или 'lexical' (решение принято без вызова модели)

    # Превращает вердикт в обычный словарь — удобно сохранять в JSON.
    def to_dict(self) -> dict:
        # asdict проходит по всем полям записи.
        return asdict(self)

    # @property: вызывается как поле v.label, без скобок.
    @property
    # Человеческая подпись итога.
    def label(self) -> str:
        # Берём подпись из словаря по значению is_clone.
        return {True: "клон", False: "не клон", None: "не определено"}[self.is_clone]


# Голосование: список голосов -> (итог, доля голосов за итог).
def aggregate(votes: List[Optional[bool]], tie_break: Optional[bool] = False) -> tuple:
    # Оставляем только распознанные голоса: None не голосует.
    known = [v for v in votes if v is not None]
    # Если ни один ответ не распознан...
    if not known:
        # ...итог неизвестен, доля 0.
        return None, 0.0
    # Число голосов «да» (True считается как 1, False как 0).
    yes = sum(known)
    # Число голосов «нет» = все распознанные минус «да».
    no = len(known) - yes
    # Ничья...
    if yes == no:
        # ...итог берём из правила tie_break (по умолчанию False = «не клон», как у авторов).
        res = tie_break
    # Не ничья...
    else:
        # ...побеждает большинство: True, если «да» больше.
        res = yes > no
    # Доля голосов за победителя; если tie_break = None (итог неизвестен), ставим 0.5.
    share = (yes if res else no) / len(known) if res is not None else 0.5
    # Возвращаем пару (итог, доля).
    return res, share


# Судья: спрашивает модель о паре кода и выносит вердикт.
class LLMJudge:
    # Настройки: клиент модели, промпт, температура, число повторов, правило ничьей, замена литералов.
    def __init__(self, client: LLMClient, prompt_id: str = "P2", temperature: Optional[float] = 0.3,
                 n_repeats: int = 1, tie_break: Optional[bool] = False, normalize_literals: bool = False):
        # Нужен хотя бы один вызов модели.
        if n_repeats < 1:
            # Иначе ошибка.
            raise ValueError("n_repeats >= 1")
        # Через этот объект отправляем запросы модели.
        self.client = client
        # Номер промпта в верхнем регистре ("p2" -> "P2").
        self.prompt_id = prompt_id.upper()
        # Температура: чем выше, тем случайнее ответы модели.
        self.temperature = temperature
        # Сколько раз спрашивать модель об одной паре (в экспериментах 3).
        self.n_repeats = n_repeats
        # Что решать при ничьей.
        self.tie_break = tie_break
        # Заменять ли числа и строки на LIT при подсчёте схожести.
        self.normalize_literals = normalize_literals

    # Главный метод: пара фрагментов -> вердикт.
    def judge(self, code1: str, code2: str, language: str = "java") -> Verdict:
        # Шаг 1: лексическая схожесть (идёт в обоснование и в отчёт).
        sim = lexical_similarity(code1, code2, language, self.normalize_literals)
        # Шаг 2: текст запроса к модели для этой пары.
        prompt = build_prompt(self.prompt_id, code1, code2)
        # Пустые списки голосов и текстов, суммарное время 0.
        votes, texts, latency = [], [], 0.0
        # Сюда сложим разобранные ответы целиком (с рассуждением, оценкой, типом клона).
        parsed_list = []
        # Шаг 3: спрашиваем модель n_repeats раз (подчёркивание — номер повтора нам не нужен).
        for _ in range(self.n_repeats):
            # Отправляем запрос и получаем ответ.
            r = self.client.generate(prompt, self.temperature)
            # Добавляем время этого ответа.
            latency += r.latency_s
            # Шаг 4: дискриминатор превращает текст ответа в True/False/None и достаёт подробности.
            p = parse_answer(r.text)
            # Сохраняем разобранный ответ.
            parsed_list.append(p)
            # Сохраняем голос.
            votes.append(p.verdict)
            # Сохраняем исходный текст ответа.
            texts.append(r.text)
        # Шаг 5: голосование.
        verdict, share = aggregate(votes, self.tie_break)
        # обоснование: рассуждение модели (если есть) + лексическая схожесть
        # Берём рассуждение из первого ответа, который совпал с итогом; если такого нет — пустая строка.
        reason = next((p.rationale for p in parsed_list if p.rationale and p.verdict == verdict), "")
        # Все оценки схожести, которые модель назвала.
        scores = [p.llm_score for p in parsed_list if p.llm_score is not None]
        # Первый названный тип клона (или None).
        ctype = next((p.clone_type for p in parsed_list if p.clone_type), None)
        # Краткая сводка: схожесть и голоса словами («да», «нет», «?»).
        summary = f"Лексическая схожесть {sim:.2f}; голоса модели: " + \
                  ", ".join({True: "да", False: "нет", None: "?"}[v] for v in votes) + "."
        # Обоснование = рассуждение модели (если есть) + сводка.
        rationale = (reason + " " if reason else "") + summary
        # Шаг 6: собираем вердикт.
        return Verdict(
            # Итог и лексическая схожесть.
            is_clone=verdict, lexical_similarity=sim,
            # Средняя оценка модели (или None, если оценок нет).
            llm_similarity=sum(scores) / len(scores) if scores else None,
            # Тип клона, голоса, доля согласия, обоснование без лишних пробелов по краям.
            clone_type=ctype, votes=votes, agreement=share, rationale=rationale.strip(),
            # Промпт, имя модели, время и исходные ответы.
            prompt_id=self.prompt_id, model=self.client.name, latency_s=latency, responses=texts,
        )  # конец Verdict
