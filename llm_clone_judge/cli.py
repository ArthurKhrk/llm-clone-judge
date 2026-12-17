"""Консольный интерфейс.

Примеры:
  python -m llm_clone_judge sim a.java b.java
  python -m llm_clone_judge judge a.java b.java --model ollama:mistral:7b --prompt P2 --repeats 3
  python -m llm_clone_judge judge a.py b.py --lang python --two-stage --low 0 --high 0.6 --json
  python -m llm_clone_judge batch data/reference/input_small.json --out out.json --check data/reference/expected_small.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .connectors import LLMError, make_client
from .judge import LLMJudge
from .similarity import lexical_similarity, similarity_bin
from .two_stage import TwoStageDetector

EXT_LANG = {".java": "java", ".c": "c", ".h": "c", ".cpp": "cpp", ".cc": "cpp", ".hpp": "cpp", ".py": "python"}


def _lang(path: str, explicit: str = None) -> str:
    return explicit or EXT_LANG.get(Path(path).suffix.lower(), "java")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="llm_clone_judge", description="Судья на основе языковой модели для выявления клонов кода")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("sim", help="лексическая схожесть пары")
    s.add_argument("file1"); s.add_argument("file2"); s.add_argument("--lang")

    j = sub.add_parser("judge", help="вердикт судьи для пары фрагментов")
    j.add_argument("file1"); j.add_argument("file2"); j.add_argument("--lang")
    j.add_argument("--model", default="ollama:mistral:7b", help="ollama:<модель> | openai:<модель> | mock")
    j.add_argument("--prompt", default="P2", choices=["P0", "P1", "P2", "P3"])
    j.add_argument("--temperature", type=float, default=0.3)
    j.add_argument("--repeats", type=int, default=1)
    j.add_argument("--two-stage", action="store_true", help="сначала традиционный детектор")
    j.add_argument("--low", type=float, default=0.2); j.add_argument("--high", type=float, default=0.9)
    j.add_argument("--json", action="store_true"); j.add_argument("--show-responses", action="store_true")

    b = sub.add_parser("batch", help="пакетная обработка файла пар (JSON/JSONL/CSV) с выводом в JSON")
    b.add_argument("input", help="файл пар: .json, .jsonl или .csv (поля id, code1, code2, language, label)")
    b.add_argument("--out", required=True, help="куда записать результат (JSON)")
    b.add_argument("--model", default="none", help="none (только детектор) | ollama:<модель> | openai:<модель> | mock")
    b.add_argument("--prompt", default="P2", choices=["P0", "P1", "P2", "P3"])
    b.add_argument("--temperature", type=float, default=0.0)
    b.add_argument("--repeats", type=int, default=1)
    b.add_argument("--low", type=float, default=0.0); b.add_argument("--high", type=float, default=0.6)
    b.add_argument("--check", help="эталонный выход (JSON) для сравнения")

    pp = sub.add_parser("pareto", help="множество Парето и выбор конфигурации судьи (XML DecisionModel или JSON)")
    pp.add_argument("input", help="модель выбора: .xml (DecisionModel) или .json")
    pp.add_argument("--out", required=True, help="куда записать результат (JSON)")
    pp.add_argument("--constraint", action="append", help="ограничение вида cons5>=0.9 (можно несколько)")
    pp.add_argument("--order", help="порядок критериев для выбора на множестве Парето, через запятую")
    pp.add_argument("--check", help="эталонный выход (JSON) для сравнения")

    a = ap.parse_args(argv)
    if a.cmd == "pareto":
        from .pareto import pareto_main
        return pareto_main(a)
    if a.cmd == "batch":  # пакетный режим читает файл пар, а не два файла с кодом
        from .batch import batch_main
        try:
            return batch_main(a)
        except LLMError as e:
            print(f"Ошибка обращения к модели: {e}", file=sys.stderr)
            return 3
    code1 = Path(a.file1).read_text(encoding="utf-8")
    code2 = Path(a.file2).read_text(encoding="utf-8")
    lang = _lang(a.file1, a.lang)

    if a.cmd == "sim":
        v = lexical_similarity(code1, code2, lang)
        print(f"{v:.4f}\t{similarity_bin(v)}")
        return 0

    try:
        judge = LLMJudge(make_client(a.model), a.prompt, a.temperature, a.repeats)
        v = TwoStageDetector(judge, a.low, a.high).detect(code1, code2, lang) if a.two_stage \
            else judge.judge(code1, code2, lang)
    except LLMError as e:
        print(f"Ошибка обращения к модели: {e}\n"
              "Проверьте, что Ollama запущена (ollama serve) и модель загружена (ollama pull <модель>),\n"
              "либо что задан OPENAI_API_KEY.", file=sys.stderr)
        return 3
    if a.json:
        d = v.to_dict()
        if not a.show_responses:
            d.pop("responses")
        print(json.dumps(d, ensure_ascii=False, indent=2))
    else:
        print(f"Вердикт: {v.label}")
        print(f"Лексическая схожесть: {v.lexical_similarity:.3f} {similarity_bin(v.lexical_similarity)}")
        if v.llm_similarity is not None:
            print(f"Оценка схожести моделью: {v.llm_similarity:.2f}")
        print(f"Согласие голосов: {v.agreement:.2f}  ({v.model}, {v.prompt_id}, {v.latency_s:.1f} с)")
        print(f"Обоснование: {v.rationale}")
        if a.show_responses:
            for i, r in enumerate(v.responses, 1):
                print(f"--- ответ {i} ---\n{r}")
    return 0 if v.is_clone is not None else 2


if __name__ == "__main__":
    sys.exit(main())
