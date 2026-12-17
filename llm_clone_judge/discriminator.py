"""Программа-дискриминатор: ответ LLM -> булев вердикт.

Как и у авторов статьи, принимаются только однозначные формы
("Yes", "No.", "Result: Yes", "Yes, they are ..."); сложные и противоречивые
ответы признаются нераспознанными (None) и не угадываются, чтобы не вносить
ошибок распознавания.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

_MD = re.compile(r"[*_`#>]+")
_STRICT = re.compile(
    r"^(?:final\s+)?(?:result|answer|verdict)?\s*[:\-]?\s*(yes|no)\b(?:[\s,.!:;)\-]|$)", re.I
)
_RESULT_ANY = re.compile(r"\b(?:result|answer|verdict)\s*[:\-]\s*(yes|no)\b", re.I)
_SCORE = re.compile(r"similarity\s*score\s*[:\-]?\s*(\d+(?:\.\d+)?)\s*(?:/\s*10)?", re.I)
_TYPE = re.compile(r"\btype[\s\-]?([1-4])\b", re.I)


@dataclass
class ParsedAnswer:
    verdict: Optional[bool]
    llm_score: Optional[float] = None  # оценка схожести 0..1 от модели (P1)
    clone_type: Optional[str] = None
    rationale: str = ""


def _clean(line: str) -> str:
    return _MD.sub("", line).strip().strip('"\'')


def parse_verdict(response: str) -> Optional[bool]:
    if not response or not response.strip():
        return None
    lines = [_clean(l) for l in response.strip().splitlines() if _clean(l)]
    found = set()
    # 1) явные метки "Result: yes" в любом месте
    for m in _RESULT_ANY.finditer(_MD.sub("", response)):
        found.add(m.group(1).lower())
    # 2) ответ в первой или последней строке
    for line in (lines[0], lines[-1]) if lines else ():
        m = _STRICT.match(line)
        if m:
            found.add(m.group(1).lower())
    if len(found) != 1:
        return None  # нет ответа или противоречие
    return found.pop() == "yes"


def parse_answer(response: str) -> ParsedAnswer:
    verdict = parse_verdict(response)
    score = None
    m = _SCORE.search(response or "")
    if m:
        try:
            score = max(0.0, min(1.0, float(m.group(1)) / 10.0))
        except ValueError:
            score = None
    t = _TYPE.search(response or "")
    lines = [_clean(l) for l in (response or "").splitlines() if _clean(l)]
    body = [l for l in lines if not _RESULT_ANY.search(l) and not _STRICT.match(l)]
    rationale = " ".join(body)
    if len(rationale) > 400:
        rationale = rationale[:397] + "..."
    return ParsedAnswer(verdict, score, f"Type-{t.group(1)}" if t else None, rationale)
