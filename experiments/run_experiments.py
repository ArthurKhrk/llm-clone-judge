"""Запуск экспериментов RQ1, RQ2 и двухэтапной схемы.

Примеры:
  # дымовой прогон всего конвейера на демо-наборе с заглушкой вместо LLM
  python experiments/run_experiments.py rq1 --models mock --data data/cn_random.jsonl --per-cell 2 --out results/smoke

  # RQ1 в сокращённом объёме: 20 пар на ячейку «диапазон × метка»
  python experiments/run_experiments.py rq1 --models ollama:llama3.1:8b ollama:mistral:7b \
      --data data/cn_random.jsonl data/bcb_random.jsonl --per-cell 20 --prompts P0 P1 P2 P3 --out results/rq1

  # RQ2: 5 повторов, температуры 0, 0.3 и максимальная
  python experiments/run_experiments.py rq2 --models ollama:mistral:7b --data data/cn_random.jsonl \
      --per-cell 10 --repeats 5 --temperatures 0 0.3 max --out results/rq2

  # двухэтапная схема по журналу ответов RQ1 (без новых вызовов LLM)
  python experiments/run_experiments.py two-stage --responses results/rq1/responses.jsonl \
      --model ollama:mistral:7b --prompt P2 --dataset cn_random --out results/two_stage
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from llm_clone_judge.connectors import MockClient, make_client  # noqa: E402
from llm_clone_judge.datasets import load_pairs, stratified_sample  # noqa: E402
from llm_clone_judge.prompts import PROMPTS  # noqa: E402
from llm_clone_judge.runner import run_rq1, run_rq2, run_two_stage_offline  # noqa: E402
from llm_clone_judge.similarity import lexical_similarity  # noqa: E402


def demo_mock() -> MockClient:
    """Заглушка для проверки конвейера: отвечает по лексической схожести с шумом.
    Её числа НЕ являются результатами LLM и в отчёт не идут."""
    import random
    import re
    rng = random.Random(0)

    def responder(prompt, temperature, n):
        blocks = re.findall(r"code[12]:\n\{(.*?)\}(?:\ncode2:|\n|$)", prompt, re.S)
        sim = lexical_similarity(blocks[0], blocks[1]) if len(blocks) == 2 else 0.5
        p_yes = min(1.0, max(0.0, (sim - 0.35) * 2))
        return "Result: yes" if rng.random() < p_yes else "Result: no"

    return MockClient(responder=responder, name="mock")


def clients(specs):
    return [demo_mock() if s == "mock" else make_client(s) for s in specs]


def load_sets(paths, per_cell):
    sets = {}
    for p in paths:
        pairs = load_pairs(p)
        sets[Path(p).stem] = stratified_sample(pairs, per_cell) if per_cell else pairs
        print(f"{Path(p).stem}: {len(sets[Path(p).stem])} пар")
    return sets


def temp_arg(v):
    return v if v == "max" else float(v)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("rq1", "rq2"):
        s = sub.add_parser(name)
        s.add_argument("--models", nargs="+", required=True)
        s.add_argument("--data", nargs="+", required=True)
        s.add_argument("--prompts", nargs="+", default=list(PROMPTS))
        s.add_argument("--per-cell", type=int, default=0, help="0 — весь набор")
        s.add_argument("--out", type=Path, required=True)
    sub.choices["rq1"].add_argument("--temperature", type=float, default=0.3)
    sub.choices["rq2"].add_argument("--repeats", type=int, default=5)
    sub.choices["rq2"].add_argument("--temperatures", nargs="+", type=temp_arg, default=[0.0, 0.3, "max"])
    t = sub.add_parser("two-stage")
    t.add_argument("--responses", type=Path, required=True)
    t.add_argument("--model", required=True); t.add_argument("--prompt", default="P2")
    t.add_argument("--dataset", required=True); t.add_argument("--out", type=Path, required=True)
    t.add_argument("--low", nargs="+", type=float, default=[0.1, 0.2, 0.3, 0.4])
    t.add_argument("--high", nargs="+", type=float, default=[0.7, 0.8, 0.9, 1.0])
    a = ap.parse_args()

    if a.cmd == "rq1":
        rows = run_rq1(clients(a.models), load_sets(a.data, a.per_cell), a.prompts, a.temperature, a.out)
    elif a.cmd == "rq2":
        sets = load_sets(a.data, a.per_cell)
        pairs = [p for v in sets.values() for p in v]
        rows = run_rq2(clients(a.models), pairs, a.prompts, a.temperatures, a.repeats, a.out)
    else:
        rows = run_two_stage_offline(a.responses, a.model, a.prompt, a.dataset, a.low, a.high, a.out)
    for r in rows:
        print(r)
    print(f"Результаты: {a.out}")


if __name__ == "__main__":
    main()
