"""Экспериментальный конвейер: прогоны RQ1, RQ2 и оценка двухэтапной схемы.

Все ответы моделей журналируются в JSONL (results/<run>/responses.jsonl), поэтому
прерванный прогон можно продолжить, а двухэтапная схема оценивается по уже
полученным ответам без повторных платных вызовов.
"""
from __future__ import annotations

import csv
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

from .connectors import LLMClient
from .datasets import CodePair
from .discriminator import parse_verdict
from .metrics import confusion, consistency_curve, f1_range_over_repeats, scores_by_bin
from .prompts import build_prompt
from .two_stage import lexical_only, simulate_offline


class ResponseLog:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.done: Dict[tuple, dict] = {}
        if self.path.exists():
            for line in self.path.open(encoding="utf-8"):
                if line.strip():
                    r = json.loads(line)
                    self.done[self.key(r)] = r

    @staticmethod
    def key(r: dict) -> tuple:
        return (r["model"], r["prompt"], str(r["temperature"]), r["dataset"], r["pair_id"], r["repeat"])

    def get(self, **k) -> Optional[dict]:
        return self.done.get(self.key(k))

    def add(self, rec: dict) -> None:
        self.done[self.key(rec)] = rec
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def query_all(client: LLMClient, pairs: Sequence[CodePair], prompt_id: str, temperature: Optional[float],
              repeats: int, log: ResponseLog, progress: bool = True) -> List[List[dict]]:
    """Возвращает для каждой пары список записей (по числу повторов)."""
    out = []
    for i, p in enumerate(pairs):
        recs = []
        for rep in range(repeats):
            key = dict(model=client.name, prompt=prompt_id, temperature=temperature,
                       dataset=p.dataset, pair_id=p.id, repeat=rep)
            rec = log.get(**key)
            if rec is None:
                prompt = build_prompt(prompt_id, p.code1, p.code2, p.language)
                t0 = time.perf_counter()
                try:
                    r = client.generate(prompt, temperature)
                    text, lat, err = r.text, r.latency_s, None
                except Exception as e:  # сбой сети/модели не должен рушить прогон
                    text, lat, err = "", time.perf_counter() - t0, str(e)
                rec = {**key, "label": p.label, "similarity": p.ensure_similarity(), "bin": p.bin,
                       "response": text, "verdict": parse_verdict(text), "latency_s": lat, "error": err}
                log.add(rec)
            recs.append(rec)
        out.append(recs)
        if progress and (i + 1) % 20 == 0:
            print(f"  {client.name} {prompt_id} T={temperature}: {i + 1}/{len(pairs)}", flush=True)
    return out


def write_csv(rows: List[dict], path: Path) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    # utf-8-sig: метка BOM, чтобы Excel распознал кодировку и не показывал кракозябры;
    # разделитель «;» — его Excel с русскими настройками использует для CSV по умолчанию
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, delimiter=";")
        w.writeheader()
        # десятичная запятая: иначе Excel с русскими настройками читает 2.5 как дату «02.май»
        w.writerows([{k: (str(v).replace(".", ",") if isinstance(v, float) else v) for k, v in r.items()} for r in rows])


def run_rq1(clients: Iterable[LLMClient], datasets: Dict[str, List[CodePair]], prompts: Sequence[str],
            temperature: float, out_dir: Path) -> List[dict]:
    """RQ1: точность выявления клонов по наборам и диапазонам схожести (1 запрос на пару)."""
    out_dir = Path(out_dir)
    log = ResponseLog(out_dir / "responses.jsonl")
    rows, bin_rows = [], []
    for client in clients:
        for ds_name, pairs in datasets.items():
            for pid in prompts:
                recs = query_all(client, pairs, pid, temperature, 1, log)
                y = [p.label for p in pairs]
                pred = [r[0]["verdict"] for r in recs]
                sc = confusion(y, pred)
                rows.append({"model": client.name, "dataset": ds_name, "prompt": pid,
                             "n": len(pairs), **sc.as_row(),
                             "f1_none_as_no": round(confusion(y, pred, unknown_as=False).f1, 3),
                             "mean_latency_s": round(sum(r[0]["latency_s"] for r in recs) / len(recs), 3)})
                for b, s in scores_by_bin(y, pred, [p.bin for p in pairs]).items():
                    bin_rows.append({"model": client.name, "dataset": ds_name, "prompt": pid, "bin": b, **s.as_row()})
    write_csv(rows, out_dir / "rq1_summary.csv")
    write_csv(bin_rows, out_dir / "rq1_by_bin.csv")
    return rows


def run_rq2(clients: Iterable[LLMClient], pairs: List[CodePair], prompts: Sequence[str],
            temperatures: Sequence, repeats: int, out_dir: Path) -> List[dict]:
    """RQ2: согласованность ответов при repeats повторных запросах и разных температурах.
    Значение 'max' в temperatures заменяется на максимальную температуру модели."""
    out_dir = Path(out_dir)
    log = ResponseLog(out_dir / "responses.jsonl")
    rows = []
    y = [p.label for p in pairs]
    for client in clients:
        for t in temperatures:
            temp = client.max_temperature if t == "max" else t
            if getattr(client, "is_reasoning", False):
                temp = None  # o3-mini: температура не настраивается
            for pid in prompts:
                recs = query_all(client, pairs, pid, temp, repeats, log)
                runs = [[r["verdict"] for r in rr] for rr in recs]
                curve = consistency_curve(runs, repeats)
                f1_rng, f1s = f1_range_over_repeats(y, runs)
                rows.append({"model": client.name, "prompt": pid, "temperature": temp,
                             **{f"cons@{k}": v for k, v in curve.items()},
                             "f1_mean": round(sum(f1s) / len(f1s), 3), "f1_range": round(f1_rng, 3)})
            if temp is None:
                break
    write_csv(rows, out_dir / "rq2_consistency.csv")
    return rows


def run_two_stage_offline(responses_path: Path, model: str, prompt: str, dataset: str,
                          grid_low: Sequence[float], grid_high: Sequence[float], out_dir: Path,
                          lexical_thresholds: Sequence[float] = (0.5, 0.6, 0.7, 0.8)) -> List[dict]:
    """Дополнительный эксперимент: схема «детектор -> LLM» по журналу ответов RQ1."""
    recs = [json.loads(l) for l in Path(responses_path).open(encoding="utf-8") if l.strip()]
    recs = [r for r in recs if r["model"] == model and r["prompt"] == prompt
            and r["dataset"] == dataset and r["repeat"] == 0]
    if not recs:
        raise ValueError("В журнале нет ответов для указанных модели/промпта/набора")
    sims = [r["similarity"] for r in recs]
    y = [r["label"] for r in recs]
    pred = [r["verdict"] for r in recs]
    lat = [r["latency_s"] for r in recs]
    full = confusion(y, pred)
    rows = [{"scheme": "LLM для всех пар", "low": "-", "high": "-", "f1": round(full.f1, 3),
             "precision": round(full.precision, 3), "recall": round(full.recall, 3),
             "llm_share": 1.0, "calls_saved": 0.0, "time_saved": 0.0}]
    for th in lexical_thresholds:
        s = lexical_only(sims, y, th)
        rows.append({"scheme": f"только детектор, порог {th}", "low": th, "high": th, "f1": round(s.f1, 3),
                     "precision": round(s.precision, 3), "recall": round(s.recall, 3),
                     "llm_share": 0.0, "calls_saved": 1.0, "time_saved": 1.0})
    for lo in grid_low:
        for hi in grid_high:
            if lo <= hi:
                rows.append({"scheme": "двухэтапная", **simulate_offline(sims, y, pred, lat, lo, hi)})
    write_csv(rows, Path(out_dir) / f"two_stage_{model.replace(':', '_')}_{prompt}_{dataset}.csv")
    return rows
