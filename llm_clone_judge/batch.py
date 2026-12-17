"""Пакетная обработка набора пар и сравнение результата с эталоном.

Вход: файл пар любого объёма в формате JSON, JSONL или CSV (поля id, code1, code2,
language; label — необязательно). Выход: JSON с результатом по каждой паре и сводкой.

Режимы:
  * model = "none" — только лексический детектор (полностью детерминирован, LLM не нужна):
    sim >= high -> клон, sim < low -> не клон, иначе пара помечается route = "llm" и
    вердикт не выносится. Этот режим используется для эталонной проверки.
  * model = "ollama:<модель>" / "openai:<модель>" / "mock" — двухэтапная схема с LLM-судьёй.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Optional

from .connectors import make_client
from .datasets import CodePair, load_pairs
from .judge import LLMJudge
from .metrics import confusion
from .similarity import lexical_similarity, similarity_bin
from .two_stage import route

SIM_TOLERANCE = 1e-6  # допуск при сравнении схожести с эталоном


def run_batch(pairs: List[CodePair], model: str = "none", prompt: str = "P2", temperature: float = 0.0,
              repeats: int = 1, low: float = 0.0, high: float = 0.6) -> Dict:
    """Обрабатывает список пар и возвращает словарь, готовый к записи в JSON."""
    judge = None
    if model != "none":
        judge = LLMJudge(make_client(model), prompt, temperature, repeats)
    rows = []
    t0 = time.perf_counter()
    for p in pairs:
        sim = lexical_similarity(p.code1, p.code2, p.language)
        r = route(sim, low, high)  # первый этап: лексический фильтр
        row = {"id": p.id, "language": p.language, "label": p.label,
               "similarity": round(sim, 6), "bin": similarity_bin(sim), "route": r.stage,
               "verdict": r.decision, "votes": [], "rationale": ""}
        if r.decision is None and judge is not None:  # второй этап: LLM-судья для неоднозначных пар
            v = judge.judge(p.code1, p.code2, p.language)
            row.update(verdict=v.is_clone, votes=v.votes, rationale=v.rationale[:500],
                       latency_s=round(v.latency_s, 3))
        rows.append(row)
    decided = [r for r in rows if r["verdict"] is not None]
    summary = {
        "pairs": len(rows),
        "decided_by_detector": sum(r["route"] != "llm" for r in rows),
        "sent_to_llm": sum(r["route"] == "llm" for r in rows),
        "clones": sum(r["verdict"] is True for r in rows),
        "not_clones": sum(r["verdict"] is False for r in rows),
        "undecided": len(rows) - len(decided),
        "seconds": round(time.perf_counter() - t0, 3),
    }
    labelled = [r for r in decided if r["label"] is not None]
    if labelled:  # метрики считаются, только если во входном файле есть разметка
        s = confusion([r["label"] for r in labelled], [r["verdict"] for r in labelled])
        summary["metrics_on_decided"] = s.as_row()
    return {"settings": {"model": model, "prompt": prompt, "temperature": temperature,
                         "repeats": repeats, "low": low, "high": high},
            "summary": summary, "pairs": rows}


def compare_with_reference(result: Dict, reference: Dict) -> List[str]:
    """Сравнивает результат с эталоном: схожесть, маршрут и вердикт каждой пары.
    Возвращает список расхождений (пустой — результат совпал с эталоном)."""
    diffs = []
    ref = {r["id"]: r for r in reference["pairs"]}
    got = {r["id"]: r for r in result["pairs"]}
    for pid in sorted(set(ref) | set(got)):
        a, b = got.get(pid), ref.get(pid)
        if a is None or b is None:
            diffs.append(f"пара {pid}: {'нет в результате' if a is None else 'нет в эталоне'}")
            continue
        if abs(a["similarity"] - b["similarity"]) > SIM_TOLERANCE:
            diffs.append(f"пара {pid}: схожесть {a['similarity']} ≠ {b['similarity']}")
        for key in ("route", "verdict"):
            if a[key] != b[key]:
                diffs.append(f"пара {pid}: {key} {a[key]} ≠ {b[key]}")
    return diffs


def batch_main(args) -> int:
    """Точка входа для команды CLI `batch`."""
    pairs = load_pairs(args.input)
    result = run_batch(pairs, args.model, args.prompt, args.temperature, args.repeats, args.low, args.high)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    s = result["summary"]
    print(f"Пар: {s['pairs']}; решил детектор: {s['decided_by_detector']}; отправлено модели: {s['sent_to_llm']}; "
          f"клонов: {s['clones']}; не клонов: {s['not_clones']}; без решения: {s['undecided']}; "
          f"время: {s['seconds']} с -> {out}")
    if "metrics_on_decided" in s:
        m = s["metrics_on_decided"]
        print(f"Метрики по решённым парам: P = {m['precision']}, R = {m['recall']}, F1 = {m['f1']}")
    if args.check:
        reference = json.loads(Path(args.check).read_text(encoding="utf-8"))
        diffs = compare_with_reference(result, reference)
        if diffs:
            print(f"ПРОВЕРКА НЕ ПРОЙДЕНА: {len(diffs)} расхождений с эталоном {args.check}")
            for d in diffs[:20]:
                print("  " + d)
            return 1
        print(f"ПРОВЕРКА ПРОЙДЕНА: результат совпадает с эталоном {args.check}")
    return 0
