"""Анализ сырых ответов авторов (LLM4CCD/results/*.csv) без новых вызовов LLM.

1) Проверка метрик прототипа: F1 по ответам авторов на CN-random и BCB-random
   сравнивается с таблицей 3 статьи (совпадение подтверждает корректность расчёта).
2) Двухэтапная схема для всех пяти моделей статьи: по вердиктам авторов и LCSSim
   считается F1 и доля пар, переданных LLM, при разных порогах low/high.

Формат results/<модель>_<набор>_prompt<N>_T<темп>_OSN<k>.csv: строка = индекс пары,
далее k вердиктов True/False/None.

python experiments/authors_results.py --root <...>/LLM4CCD --out results/authors
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from llm_clone_judge.metrics import confusion  # noqa: E402
from llm_clone_judge.runner import write_csv  # noqa: E402
from llm_clone_judge.two_stage import lexical_only, simulate_offline  # noqa: E402

PROMPT_OF = {0: "P0", 3: "P1", 4: "P2", 7: "P3"}
SETS = {"Java-random": "cn_random", "JavaBCB-random": "bcb_random"}
PAPER_F1_CN = {  # табл. 3 статьи, CN-random
    ("o3-mini", "P0"): 0.943, ("o3-mini", "P1"): 0.873, ("o3-mini", "P2"): 0.929, ("o3-mini", "P3"): 0.864,
    ("gpt-4o", "P0"): 0.899, ("gpt-4o", "P1"): 0.772, ("gpt-4o", "P2"): 0.805, ("gpt-4o", "P3"): 0.729,
    ("gpt-4o-mini", "P0"): 0.832, ("gpt-4o-mini", "P1"): 0.363, ("gpt-4o-mini", "P2"): 0.376, ("gpt-4o-mini", "P3"): 0.345,
    ("mistral", "P0"): 0.474, ("mistral", "P1"): 0.877, ("mistral", "P2"): 0.934, ("mistral", "P3"): 0.908,
    ("llama3.1", "P0"): 0.548, ("llama3.1", "P1"): 0.758, ("llama3.1", "P2"): 0.730, ("llama3.1", "P3"): 0.751,
}
NAME = re.compile(r"^(?P<model>.+)_(?P<ds>[^_]+)_prompt(?P<p>\d+)_T(?P<t>[\d.]+)_OSN(?P<k>\d+)\.csv$")


def parse(v):
    v = v.strip()
    return True if v == "True" else False if v == "False" else None


def read_verdicts(path: Path) -> dict:
    out = {}
    with path.open(encoding="utf-8") as f:
        for row in csv.reader(f):
            if row and row[0].strip().isdigit():
                out[int(row[0])] = parse(row[1]) if len(row) > 1 else None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("results/authors"))
    a = ap.parse_args()

    # для каждой (модель, набор, промпт) при T=0.3 берём файл OSN1, иначе первый повтор из OSN5
    chosen = {}
    for p in sorted((a.root / "results").glob("*.csv")):
        m = NAME.match(p.name)
        if not m or m["ds"] not in SETS or int(m["p"]) not in PROMPT_OF or m["t"] != "0.3":
            continue
        key = (m["model"], m["ds"], PROMPT_OF[int(m["p"])])
        if key not in chosen or m["k"] == "1":
            chosen[key] = p

    check_rows, ts_rows, best_rows = [], [], []
    for (model, ds, pid), path in sorted(chosen.items()):
        cases = json.loads((a.root / f"{ds}testCase.json").read_text(encoding="utf-8"))
        ver = read_verdicts(path)
        idx = [i for i in range(len(cases)) if i in ver]
        y = [bool(int(cases[i]["ifClone"])) for i in idx]
        sims = [float(cases[i]["LCSSim"]) for i in idx]
        pred = [ver[i] for i in idx]
        s2 = confusion(y, pred)  # нераспознанные исключены (как у авторов)
        s = confusion(y, pred, unknown_as=False)  # нераспознанные -> «нет»
        paper = PAPER_F1_CN.get((model, pid)) if ds == "Java-random" else None
        check_rows.append({"model": model, "dataset": SETS[ds], "prompt": pid, "file": path.name, "n": len(idx),
                           "unknown": s.unknown, "f1_none_as_no": round(s.f1, 3), "f1_none_excluded": round(s2.f1, 3),
                           "precision": round(s2.precision, 3), "recall": round(s2.recall, 3),
                           "f1_paper": paper if paper is not None else ""})
        grid = [simulate_offline(sims, y, pred, [1.0] * len(idx), lo, hi)
                for lo in (0.0, 0.1, 0.2, 0.3, 0.4) for hi in (0.6, 0.7, 0.8, 0.9, 1.01)]
        for g in grid:
            ts_rows.append({"model": model, "dataset": SETS[ds], "prompt": pid, **g})
        full = next(g for g in grid if g["low"] == 0.0 and g["high"] == 1.01)
        ok = [g for g in grid if g["f1"] >= full["f1"] - 0.01]  # F1 не хуже, чем без фильтра, с допуском 0,01
        b = max(ok, key=lambda g: g["calls_saved"])
        best_rows.append({"model": model, "dataset": SETS[ds], "prompt": pid, "f1_llm_all": full["f1"],
                          "low": b["low"], "high": b["high"], "f1_two_stage": b["f1"], "calls_saved": b["calls_saved"]})

    for ds, name in SETS.items():
        cases = json.loads((a.root / f"{ds}testCase.json").read_text(encoding="utf-8"))
        y = [bool(int(c["ifClone"])) for c in cases]
        sims = [float(c["LCSSim"]) for c in cases]
        for th in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
            s = lexical_only(sims, y, th)
            best_rows.append({"model": "только детектор", "dataset": name, "prompt": f"порог {th}",
                              "f1_llm_all": "", "low": th, "high": th, "f1_two_stage": round(s.f1, 3),
                              "calls_saved": 1.0})

    a.out.mkdir(parents=True, exist_ok=True)
    write_csv(check_rows, a.out / "authors_rq1_check.csv")
    write_csv(ts_rows, a.out / "authors_two_stage_grid.csv")
    write_csv(best_rows, a.out / "authors_two_stage_best.csv")
    print("Проверка метрик (CN-random, F1 по ответам авторов против табл. 3 статьи):")
    for r in check_rows:
        if r["dataset"] == "cn_random":
            print(f"  {r['model']:12s} {r['prompt']}: наш F1 {r['f1_none_excluded']:.3f} "
                  f"(если нераспознанные = «нет»: {r['f1_none_as_no']:.3f}), в статье {r['f1_paper']}, "
                  f"нераспознанных {r['unknown']}")
    print("\nДвухэтапная схема (F1 не хуже полного прогона LLM более чем на 0,01, максимум сэкономленных вызовов):")
    for r in best_rows:
        print("  ", r)
    print(f"\nТаблицы -> {a.out}")


if __name__ == "__main__":
    main()
