"""Многокритериальный выбор конфигурации LLM-судьи (дисциплина «Методы принятия решений»).

Альтернатива — конфигурация судьи (модель, промпт, схема), критерии — F1 на CN-random,
F1 на BCB-random, доля пар, отправляемых в LLM, и согласованность cons@5.
Модуль строит множество Парето, для каждой доминируемой альтернативы указывает,
какие альтернативы её доминируют (поле linkedTo, как в форматах курса), и выбирает
итоговую альтернативу: ограничения «критерий >= порог», затем лексикографический порядок.

Вход: XML в формате DecisionModel (Criteria/Criterion с атрибутом goal, Alternatives/Alternative)
или JSON {"criteria": [{"name", "goal"}], "alternatives": [{"name", "scores": {...}}]}.
Выход: JSON с вариантами, флагом nodominated и выбранной альтернативой.
"""
import json
import xml.etree.ElementTree as ET
from typing import Dict, List, Optional, Sequence, Tuple

Criterion = Dict[str, str]          # {"name": ..., "goal": "maximize" | "minimize"}
Alternative = Dict[str, object]     # {"name": ..., "scores": {criterion: value}}


def load_model(path: str) -> Tuple[List[Criterion], List[Alternative]]:
    """Читает модель выбора из XML (DecisionModel) или JSON."""
    if path.lower().endswith(".json"):
        with open(path, encoding="utf-8-sig") as f:
            d = json.load(f)
        crit = [{"name": c["name"], "goal": c.get("goal", "maximize")} for c in d["criteria"]]
        alts = [{"name": a["name"], "scores": {k: float(v) for k, v in a["scores"].items()}}
                for a in d["alternatives"]]
        return crit, alts
    root = ET.parse(path).getroot()
    crit = [{"name": c.get("name"), "goal": c.get("goal", "maximize")}
            for c in root.find("Criteria").findall("Criterion")]
    alts = []
    for a in root.find("Alternatives").findall("Alternative"):
        scores = {c["name"]: float(a.find(c["name"]).text) for c in crit}
        alts.append({"name": a.get("name") or a.get("id"), "scores": scores})
    return crit, alts


def dominates(a: Dict[str, float], b: Dict[str, float], crit: Sequence[Criterion]) -> bool:
    """a доминирует b: не хуже по всем критериям и строго лучше хотя бы по одному."""
    better = False
    for c in crit:
        x, y = a[c["name"]], b[c["name"]]
        if c["goal"] == "minimize":
            x, y = -x, -y
        if x < y:
            return False
        if x > y:
            better = True
    return better


def pareto(crit: Sequence[Criterion], alts: Sequence[Alternative]) -> List[dict]:
    """Для каждой альтернативы — флаг недоминируемости и список доминирующих альтернатив."""
    out = []
    for a in alts:
        dom_by = [b["name"] for b in alts if b is not a and dominates(b["scores"], a["scores"], crit)]
        out.append({"name": a["name"], "nodominated": not dom_by,
                    "scores": [a["scores"][c["name"]] for c in crit], "linkedTo": dom_by})
    return out


def choose(crit: Sequence[Criterion], alts: Sequence[Alternative],
           constraints: Optional[Dict[str, float]] = None,
           order: Optional[Sequence[str]] = None) -> Optional[str]:
    """Выбор на множестве Парето: ограничения вида «критерий не хуже порога»,
    затем лексикографическое сравнение по критериям в порядке order."""
    goals = {c["name"]: c["goal"] for c in crit}
    front = [a for a, p in zip(alts, pareto(crit, alts)) if p["nodominated"]]
    for name, bound in (constraints or {}).items():
        front = [a for a in front if (a["scores"][name] >= bound if goals[name] == "maximize"
                                      else a["scores"][name] <= bound)]
    if not front:
        return None
    order = list(order or [c["name"] for c in crit])
    key = lambda a: tuple(a["scores"][n] if goals[n] == "maximize" else -a["scores"][n] for n in order)
    return max(front, key=key)["name"]


def pareto_main(args) -> int:
    crit, alts = load_model(args.input)
    constraints = {}
    for item in args.constraint or []:
        name, value = item.split(">=") if ">=" in item else item.split("<=")
        constraints[name.strip()] = float(value)
    order = [s.strip() for s in args.order.split(",")] if args.order else None
    variants = pareto(crit, alts)
    best = choose(crit, alts, constraints, order)
    result = {"criteria": crit, "variants": variants,
              "pareto": [v["name"] for v in variants if v["nodominated"]],
              "constraints": constraints, "order": order or [c["name"] for c in crit], "choice": best}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"Альтернатив: {len(alts)}; недоминируемых: {len(result['pareto'])}")
    for v in variants:
        if v["nodominated"]:
            print("  ", v["name"], v["scores"])
    print(f"Выбор с ограничениями {constraints}: {best} -> {args.out}")
    if args.check:
        with open(args.check, encoding="utf-8") as f:
            ref = json.load(f)
        ok = ref["pareto"] == result["pareto"] and ref["choice"] == result["choice"]
        print("ПРОВЕРКА ПРОЙДЕНА" if ok else "ПРОВЕРКА НЕ ПРОЙДЕНА")
        return 0 if ok else 1
    return 0
