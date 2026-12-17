"""Часть экспериментов, не требующая LLM: лексическая схожесть, базовая линия
«только детектор» и доля пар, которую двухэтапная схема передаёт LLM.

python experiments/lexical_baseline.py data/cn_random.jsonl --out results/lexical_cn
"""
import argparse
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from llm_clone_judge.datasets import load_pairs  # noqa: E402
from llm_clone_judge.runner import write_csv  # noqa: E402
from llm_clone_judge.two_stage import lexical_only, route  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data"); ap.add_argument("--out", type=Path, default=Path("results/lexical"))
    a = ap.parse_args()
    pairs = load_pairs(a.data)
    sims = [p.ensure_similarity() for p in pairs]
    y = [p.label for p in pairs]

    by_type = defaultdict(list)
    for p, s in zip(pairs, sims):
        by_type[p.clone_type or "не клон"].append(s)
    type_rows = [{"group": k, "n": len(v), "sim_min": round(min(v), 3), "sim_mean": round(sum(v) / len(v), 3),
                  "sim_max": round(max(v), 3)} for k, v in sorted(by_type.items())]

    base_rows = []
    for th in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        s = lexical_only(sims, y, th)
        base_rows.append({"threshold": th, **s.as_row()})

    route_rows = []
    for lo in (0.2, 0.3, 0.4):
        for hi in (0.8, 0.9, 1.0):
            st = [route(s, lo, hi) for s in sims]
            to_llm = sum(r.decision is None for r in st)
            # ошибки, которые детектор делает сам (до LLM) — нижняя граница потерь качества
            err = sum(1 for r, t in zip(st, y) if r.decision is not None and r.decision != t)
            route_rows.append({"low": lo, "high": hi, "to_llm": to_llm, "llm_share": round(to_llm / len(sims), 3),
                               "calls_saved": round(1 - to_llm / len(sims), 3), "detector_errors": err})
    write_csv(type_rows, a.out / "similarity_by_type.csv")
    write_csv(base_rows, a.out / "lexical_only.csv")
    write_csv(route_rows, a.out / "two_stage_routing.csv")
    for rows in (type_rows, base_rows, route_rows):
        for r in rows:
            print(r)
        print()


if __name__ == "__main__":
    main()
