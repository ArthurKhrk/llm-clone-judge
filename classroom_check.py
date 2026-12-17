"""Проверка проекта на компьютере в аудитории: один запуск, только стандартная библиотека Python.

Что проверяется (без видеокарты и без интернета):
  1. Модульные тесты (pytest; при отсутствии ставится из папки wheels без интернета).
  2. Лексическая схожесть трёх пар иллюстративного примера (0,524 / 1,000 / 0,411).
  3. Пакетная обработка эталонных входов (JSON, CSV, 35 пар) и сравнение с эталонными выходами.
  4. Выбор конфигурации судьи: множество Парето (6 из 16) и итоговый выбор Mistral_P2_2st.
  5. Эксперимент 1: пересчёт F1 по сырым ответам авторов — совпадение с 20 значениями статьи.
  6. Эксперименты 2 -> 4 -> 6: двухэтапная схема по журналу ответов моделей из Kaggle
     пересчитывается заново и сравнивается с входом модели выбора.
  7. Живой вызов языковой модели — только если на компьютере запущена Ollama (иначе пропуск).

Запуск из папки кода:      python classroom_check.py
Указать папку с наборами:  python classroom_check.py --sets "<путь к папке наборов>"
Результат печатается на экран и сохраняется в classroom_check_log.txt.
"""
import argparse
import csv
import io
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from llm_clone_judge.batch import compare_with_reference, run_batch  # noqa: E402
from llm_clone_judge.datasets import load_pairs  # noqa: E402
from llm_clone_judge.pareto import choose, load_model, pareto  # noqa: E402
from llm_clone_judge.similarity import lexical_similarity  # noqa: E402

LOG = []
RESULTS = []  # (номер, название, статус, подробности)


def say(text=""):
    print(text, flush=True)
    LOG.append(text)


def step(num, title, func):
    say(f"\n=== {num}. {title} ===")
    t0 = time.perf_counter()
    try:
        status, details = func()
    except Exception as e:  # проверка не должна обрываться на одном шаге
        status, details = "ОШИБКА", f"{type(e).__name__}: {e}"
    dt = time.perf_counter() - t0
    say(f"--> {status}: {details} ({dt:.1f} с)")
    RESULTS.append((num, title, status, details))


# ---------------------------------------------------------------- 1. тесты
def check_tests():
    def has_pytest():
        r = subprocess.run([sys.executable, "-c", "import pytest"], capture_output=True)
        return r.returncode == 0

    if not has_pytest():
        wheels = HERE / "wheels"
        if not wheels.is_dir():
            return "ПРОПУСК", "pytest не установлен и нет папки wheels"
        say("pytest не найден — устанавливаю из папки wheels (без интернета)...")
        cmd = [sys.executable, "-m", "pip", "install", "--no-index", "--find-links", str(wheels), "pytest"]
        if sys.prefix == getattr(sys, "base_prefix", sys.prefix):  # не в venv: ставим только для пользователя
            cmd.insert(4, "--user")
        r = subprocess.run(cmd, capture_output=True, text=True)
        say((r.stdout + r.stderr).strip()[-600:])
        if not has_pytest():
            return "ПРОПУСК", "pytest установить не удалось; остальные проверки идут без него"
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests"],
                       cwd=HERE, capture_output=True, text=True)
    tail = [ln for ln in r.stdout.strip().splitlines() if ln.strip()]
    for ln in tail[-15:]:
        say("   " + ln)
    last = tail[-1] if tail else r.stderr.strip()[-300:]
    return ("OK" if r.returncode == 0 else "ОШИБКА"), last


# ---------------------------------------------------------------- 2. схожесть
def check_similarity():
    expected = {"ex1_codenet": 0.524, "ex2_type2": 1.000, "ex3_type4": 0.411}
    lang = {".java": "java", ".py": "python"}
    bad = []
    for name, exp in expected.items():
        d = HERE / "data" / "examples" / name
        a, b = sorted(d.iterdir())
        s = lexical_similarity(a.read_text(encoding="utf-8"), b.read_text(encoding="utf-8"), lang[a.suffix])
        ok = abs(round(s, 3) - exp) < 1e-9
        say(f"   {name:12s} sim = {s:.4f}   ожидалось {exp:.3f}   {'совпало' if ok else 'НЕ СОВПАЛО'}")
        if not ok:
            bad.append(name)
    return ("OK", "3 из 3 пар совпали с отчётом (табл. 1.3)") if not bad else ("ОШИБКА", f"расхождение: {bad}")


# ---------------------------------------------------------------- 3. пакетная обработка
def check_batch():
    ref = HERE / "data" / "reference"
    cases = [("input_small.json", "expected_small.json"), ("input_small.csv", "expected_small.json"),
             ("input_medium.json", "expected_medium.json")]
    bad = []
    for inp, exp in cases:
        res = run_batch(load_pairs(str(ref / inp)))
        diffs = compare_with_reference(res, json.loads((ref / exp).read_text(encoding="utf-8")))
        s = res["summary"]
        say(f"   {inp:18s} пар {s['pairs']:3d}, решил детектор {s['decided_by_detector']:3d}, "
            f"модели {s['sent_to_llm']:3d} -> {'совпадает с ' + exp if not diffs else 'РАСХОЖДЕНИЯ: ' + '; '.join(diffs[:3])}")
        if diffs:
            bad.append(inp)
    return ("OK", "3 из 3 входов совпали с эталонными выходами") if not bad else ("ОШИБКА", f"расхождение: {bad}")


# ---------------------------------------------------------------- 4. Парето
def check_pareto():
    base = HERE / "data" / "decision"
    crit, alts = load_model(str(base / "judge_configs.xml"))
    ref = json.loads((base / "expected_pareto.json").read_text(encoding="utf-8"))
    front = [v["name"] for v in pareto(crit, alts) if v["nodominated"]]
    best = choose(crit, alts, {"cons5": 0.9}, ["llm_share", "f1_cn", "f1_bcb"])
    say(f"   альтернатив {len(alts)}, недоминируемых {len(front)}: {', '.join(front)}")
    say(f"   выбор при cons5 >= 0,9 и минимуме доли вызовов модели: {best}")
    ok = front == ref["pareto"] and best == ref["choice"]
    return ("OK", f"Парето {len(front)} из {len(alts)}, выбор {best} — как в отчёте (табл. 1.8)") if ok \
        else ("ОШИБКА", "результат отличается от data/decision/expected_pareto.json")


# ---------------------------------------------------------------- 5. эксперимент 1
def check_authors(sets: Path):
    root = sets / "эксп1_сверка_с_авторами" / "вход" / "LLM4CCD" if sets else None
    if not root or not root.is_dir():
        return "ПРОПУСК", "не найдена папка наборов с эксп1 (укажите --sets)"
    out = Path(tempfile.mkdtemp(prefix="authors_"))
    r = subprocess.run([sys.executable, str(HERE / "experiments" / "authors_results.py"), "--root", str(root),
                        "--out", str(out)], capture_output=True, text=True, cwd=HERE)
    if r.returncode != 0:
        return "ОШИБКА", r.stderr.strip()[-300:]
    text = (out / "authors_rq1_check.csv").read_text(encoding="utf-8-sig")
    rows = [r for r in csv.DictReader(io.StringIO(text), delimiter=";") if r["f1_paper"].strip()]  # CN-random
    num = lambda v: float(str(v).replace(",", "."))
    same = 0
    for row in rows:
        ok = abs(num(row["f1_none_excluded"]) - num(row["f1_paper"])) < 0.0005
        same += ok
        say(f"   {row['model']:12s} {row['prompt']}: наш F1 {num(row['f1_none_excluded']):.3f}, "
            f"в статье {num(row['f1_paper']):.3f} {'' if ok else '  <-- РАСХОЖДЕНИЕ'}")
    return ("OK" if same == len(rows) == 20 else "ОШИБКА"), f"совпало {same} из {len(rows)} значений таблицы 3 статьи"


# ---------------------------------------------------------------- 6. эксперименты 2 -> 4 -> 6
def check_chain(sets: Path):
    log = sets / "эксп2_RQ1_точность" / "выход" / "responses.jsonl" if sets else None
    if not log or not log.is_file():
        return "ПРОПУСК", "не найден журнал ответов эксперимента 2 (укажите --sets)"
    from collections import defaultdict
    from llm_clone_judge.two_stage import simulate_offline
    groups = defaultdict(list)
    with open(log, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            groups[(r["model"], r["prompt"], r["dataset"])].append(r)
    short = {"ollama:mistral:7b": "Mistral", "ollama:llama3.1:8b": "Llama31"}
    _, alts = load_model(str(HERE / "data" / "decision" / "judge_configs.json"))
    want = {a["name"]: a["scores"] for a in alts}
    bad, n = [], 0
    for (model, prompt, ds), v in sorted(groups.items()):
        args = ([r["similarity"] for r in v], [r["label"] for r in v], [r["verdict"] for r in v],
                [r["latency_s"] for r in v])
        for scheme, high in (("all", 1.01), ("2st", 0.6)):
            o = simulate_offline(*args, 0, high)
            name = f"{short[model]}_{prompt}_{scheme}"
            key = "f1_cn" if ds == "cn_random" else "f1_bcb"
            n += 1
            if abs(o["f1"] - want[name][key]) > 1e-9:
                bad.append(f"{name}/{key}")
    m = want["Mistral_P2_2st"]
    say(f"   пересчитано {n} значений F1 по {sum(len(v) for v in groups.values())} ответам моделей")
    say(f"   Mistral P2, двухэтапная: F1 CN {m['f1_cn']:.3f}, F1 BCB {m['f1_bcb']:.3f}, доля вызовов модели {m['llm_share']:.3f}")
    return ("OK", f"{n} из {n} значений совпали с входом модели выбора") if not bad else ("ОШИБКА", f"расхождение: {bad[:5]}")


# ---------------------------------------------------------------- 7. живая LLM
def check_ollama(model: str):
    host = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
    try:
        with urllib.request.urlopen(host + "/api/tags", timeout=2) as resp:
            tags = [m["name"] for m in json.load(resp).get("models", [])]
    except Exception:
        return "ПРОПУСК", "Ollama не запущена — живой вызов модели не проверялся (ответы моделей — в наборах эксп. 2–3)"
    if not any(t == model or t.startswith(model + ":") for t in tags):
        return "ПРОПУСК", f"Ollama запущена, но модели {model} нет (есть: {', '.join(tags) or 'ничего'})"
    from llm_clone_judge.connectors import OllamaClient
    from llm_clone_judge.judge import LLMJudge
    d = HERE / "data" / "examples" / "ex3_type4"
    v = LLMJudge(OllamaClient(model), "P2", 0.3, 1).judge((d / "a.py").read_text(encoding="utf-8"),
                                                          (d / "b.py").read_text(encoding="utf-8"), "python")
    say(f"   пара 3 (Type-4): вердикт «{v.label}», голоса {v.votes}, {v.latency_s:.1f} с")
    return "OK", f"модель {model} ответила: {v.label}"


def find_sets(explicit):
    if explicit:
        return Path(explicit)
    name = "наборы входных и выходных файлов"
    for p in [HERE / name, HERE.parent / name, HERE.parent.parent / name]:
        if p.is_dir():
            return p
    return None


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="Проверка проекта LLM-судьи на компьютере в аудитории")
    ap.add_argument("--sets", help="папка «наборы входных и выходных файлов» (по умолчанию ищется рядом)")
    ap.add_argument("--model", default="mistral:7b", help="модель Ollama для шага 7")
    ap.add_argument("--no-tests", action="store_true", help="не запускать pytest")
    a = ap.parse_args()
    sets = find_sets(a.sets)
    say(f"Проверка проекта llm-clone-judge — {time.strftime('%d.%m.%Y %H:%M')}")
    say(f"Python {sys.version.split()[0]} ({sys.executable})")
    say(f"Папка кода: {HERE}")
    say(f"Папка наборов: {sets or 'не найдена'}")
    if sys.version_info < (3, 8):
        say("Нужен Python 3.8 или новее.")
        return 2
    if not a.no_tests:
        step(1, "Модульные тесты (pytest)", check_tests)
    step(2, "Лексическая схожесть на иллюстративном примере", check_similarity)
    step(3, "Пакетная обработка и сверка с эталонными выходами", check_batch)
    step(4, "Выбор конфигурации судьи (множество Парето)", check_pareto)
    step(5, "Эксперимент 1: F1 по ответам авторов против статьи", lambda: check_authors(sets))
    step(6, "Эксперименты 2 -> 4 -> 6: пересчёт двухэтапной схемы по журналу Kaggle", lambda: check_chain(sets))
    step(7, "Живой вызов языковой модели через Ollama (необязательно)", lambda: check_ollama(a.model))

    say("\n" + "=" * 70)
    say("ИТОГ")
    for num, title, status, details in RESULTS:
        say(f"  {num}. [{status:7s}] {title}")
    failed = [r for r in RESULTS if r[2] == "ОШИБКА"]
    say("=" * 70)
    say("ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ" if not failed else f"ЕСТЬ ОШИБКИ: {len(failed)}")
    (HERE / "classroom_check_log.txt").write_text("\n".join(LOG) + "\n", encoding="utf-8")
    say(f"Журнал: {HERE / 'classroom_check_log.txt'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
