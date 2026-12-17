"""Алгоритм LLM-судьи для пары фрагментов кода.

1. Нормализация и расчёт лексической схожести (коэффициент Левенштейна).
2. Построение промпта Pk для пары.
3. n вызовов модели с температурой T.
4. Дискриминатор: каждый ответ -> True / False / None.
5. Агрегирование: большинство голосов среди распознанных ответов
   (при равенстве — правило tie_break; при отсутствии распознанных — None).
6. Вердикт + оценка схожести + краткое обоснование.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import List, Optional

from .connectors import LLMClient
from .discriminator import parse_answer
from .prompts import build_prompt
from .similarity import lexical_similarity


@dataclass
class Verdict:
    is_clone: Optional[bool]
    lexical_similarity: float
    llm_similarity: Optional[float]
    clone_type: Optional[str]
    votes: List[Optional[bool]]
    agreement: float  # доля голосов за итоговый вердикт среди распознанных
    rationale: str
    prompt_id: str
    model: str
    latency_s: float
    responses: List[str] = field(default_factory=list)
    source: str = "llm"  # 'llm' или 'lexical' (решение принято без вызова модели)

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def label(self) -> str:
        return {True: "клон", False: "не клон", None: "не определено"}[self.is_clone]


def aggregate(votes: List[Optional[bool]], tie_break: Optional[bool] = False) -> tuple:
    known = [v for v in votes if v is not None]
    if not known:
        return None, 0.0
    yes = sum(known)
    no = len(known) - yes
    if yes == no:
        res = tie_break
    else:
        res = yes > no
    share = (yes if res else no) / len(known) if res is not None else 0.5
    return res, share


class LLMJudge:
    def __init__(self, client: LLMClient, prompt_id: str = "P2", temperature: Optional[float] = 0.3,
                 n_repeats: int = 1, tie_break: Optional[bool] = False, normalize_literals: bool = False):
        if n_repeats < 1:
            raise ValueError("n_repeats >= 1")
        self.client = client
        self.prompt_id = prompt_id.upper()
        self.temperature = temperature
        self.n_repeats = n_repeats
        self.tie_break = tie_break
        self.normalize_literals = normalize_literals

    def judge(self, code1: str, code2: str, language: str = "java") -> Verdict:
        sim = lexical_similarity(code1, code2, language, self.normalize_literals)
        prompt = build_prompt(self.prompt_id, code1, code2, language)
        votes, texts, latency = [], [], 0.0
        parsed_list = []
        for _ in range(self.n_repeats):
            r = self.client.generate(prompt, self.temperature)
            latency += r.latency_s
            p = parse_answer(r.text)
            parsed_list.append(p)
            votes.append(p.verdict)
            texts.append(r.text)
        verdict, share = aggregate(votes, self.tie_break)
        # обоснование: рассуждение модели (если есть) + лексическая схожесть
        reason = next((p.rationale for p in parsed_list if p.rationale and p.verdict == verdict), "")
        scores = [p.llm_score for p in parsed_list if p.llm_score is not None]
        ctype = next((p.clone_type for p in parsed_list if p.clone_type), None)
        summary = f"Лексическая схожесть {sim:.2f}; голоса модели: " + \
                  ", ".join({True: "да", False: "нет", None: "?"}[v] for v in votes) + "."
        rationale = (reason + " " if reason else "") + summary
        return Verdict(
            is_clone=verdict, lexical_similarity=sim,
            llm_similarity=sum(scores) / len(scores) if scores else None,
            clone_type=ctype, votes=votes, agreement=share, rationale=rationale.strip(),
            prompt_id=self.prompt_id, model=self.client.name, latency_s=latency, responses=texts,
        )
