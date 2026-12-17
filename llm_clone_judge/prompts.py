"""Шаблоны промптов P0–P3 (Zhu et al., 2025, табл. 2) в точности как у авторов.

Соответствие номерам из архива авторов (Zenodo 15019503, LLM4CCD/prompt.json и batchFiles):
  P0 <- prompt0 (Khajezade et al., ICPC 2024);
  P1 <- prompt3 (Dou et al.: подробное рассуждение — «Reasoning»);
  P2 <- prompt4 (Dou et al.: оценка 0–10, тип клона, рассуждение — «Integrated»);
Соответствие P1/P2 подтверждено пересчётом F1 по сырым ответам авторов (совпадение с табл. 3 статьи).
  P3 <- prompt7 (Dou et al.: сначала наиболее похожие строки — «Similar Line»).
Код вставляется так же, как у авторов: «code1:\\n{<код>}\\ncode2:\\n{<код>}».

Если существует data/prompts_authors.json (его создаёт experiments/convert_authors.py,
извлекая шаблоны прямо из batch-файлов авторов), шаблоны берутся из него.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict

C1, C2 = "<<CODE1>>", "<<CODE2>>"
_CODE = "code1:\n{" + C1 + "}\ncode2:\n{" + C2 + "}"
AUTHOR_IDS = {"P0": 0, "P1": 3, "P2": 4, "P3": 7}


@dataclass(frozen=True)
class PromptTemplate:
    pid: str
    template: str
    source: str
    exact: bool = True

    def render(self, code1: str, code2: str, language: str = "java") -> str:
        pre, rest = self.template.split(C1, 1)
        mid, post = rest.split(C2, 1)
        return pre + code1 + mid + code2 + post


_DEFAULTS = {
    "P0": (_CODE + "\nDo code 1 and code 2 solve identical problems with the same inputs and outputs ? "
                   "answer with yes or no and no explanation.", "Khajezade et al., 2024 (prompt0)"),
    "P2": ("Please analyze the following two code snippets to assess their similarity and determine if they "
           "are code clones. Provide a similarity score between 0 and 10, where a higher score indicates more "
           "similarity. Additionally, identify the type of code clone they represent and present a detailed "
           "reasoning process for detecting code clones. The response should be ‘yes’ or ‘no’. "
           "ONLY output 'yes' or 'no' and do not output any other informations.\n\n" + _CODE + "\n",
           "Dou et al., 2023 (prompt4, Integrated)"),
    "P1": ("Please provide a detailed reasoning process for detecting code clones in the following two code "
           "snippets. Based on your analysis, respond with ‘yes’ if the code snippets are clones or "
           "‘no’ if they are not. Only output 'yes' or 'no' and do not output any other informations. \n"
           + _CODE + "\n", "Dou et al., 2023 (prompt3, Reasoning)"),
    "P3": ("Please analyze the following two code snippets for code clone detection. You should first report "
           "which lines of code are more similar. Then based on the report, please answer whether these two "
           "codes are a clone pair. The response should be ‘yes’ or ‘no’. ONLY output 'yes' "
           "or 'no' and do not output any other informations. \n" + _CODE + "\n",
           "Dou et al., 2023 (prompt7, Similar Line)"),
}


def _load() -> Dict[str, PromptTemplate]:
    prompts = {k: PromptTemplate(k, t, s) for k, (t, s) in _DEFAULTS.items()}
    path = Path(os.environ.get("LLM_JUDGE_PROMPTS", Path(__file__).resolve().parents[1] / "data" / "prompts_authors.json"))
    if path.exists():
        for k, t in json.loads(path.read_text(encoding="utf-8")).items():
            if k in prompts and C1 in t and C2 in t:
                prompts[k] = PromptTemplate(k, t, prompts[k].source + ", из batch-файлов авторов")
    return prompts


PROMPTS: Dict[str, PromptTemplate] = _load()


def build_prompt(pid: str, code1: str, code2: str, language: str = "java") -> str:
    try:
        return PROMPTS[pid.upper()].render(code1, code2, language)
    except KeyError as e:
        raise ValueError(f"Неизвестный промпт {pid!r}; доступны {sorted(PROMPTS)}") from e
