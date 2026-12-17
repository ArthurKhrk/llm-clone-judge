"""Конвертация архива авторов (Zenodo 15019503, папка LLM4CCD) в JSONL прототипа.

Исходные *testCase.json содержат пути к файлам и метки, но не сам код. Код берётся из
batchFiles: это запросы, отправленные авторами в OpenAI Batch API (по строке на пару,
custom_id = "<индекс пары>_<повтор>"); из запросов с prompt0 код извлекается по разметке
«code1:\\n{...}\\ncode2:\\n{...}». Схожесть — поле LCSSim авторов (по ней строились диапазоны).
Заодно из batch-файлов извлекаются точные шаблоны P0–P3 -> data/prompts_authors.json.

python experiments/convert_authors.py --root <...>/LLM4CCD --out data
"""
import argparse
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SETS = {  # имя у авторов -> (имя в прототипе, язык)
    "Java-random": ("cn_random", "java"),
    "JavaBCB-random": ("bcb_random", "java"),
    "Java-average": ("cn_average", "java"),
    "JavaBCB-average": ("bcb_average", "java"),
    "C-random": ("cn_random_c", "c"),
    "C++-random": ("cn_random_cpp", "cpp"),
    "Python-random": ("cn_random_python", "python"),
}
AUTHOR_IDS = {"P0": 0, "P1": 3, "P2": 4, "P3": 7}
HEAD, MID, TAIL0 = "code1:\n{", "}\ncode2:\n{", "}\nDo code 1 and code 2"


def batch_contents(bf: Path, ds: str, prompt: int) -> dict:
    """index -> текст запроса; берётся группа файлов (модель/T/OSN) с наибольшим покрытием."""
    groups = defaultdict(list)
    for p in bf.glob(f"*_{ds}_prompt{prompt}_*.jsonl"):
        groups[p.name.rsplit("_", 1)[0]].append(p)
    best = {}
    for key in sorted(groups):
        got = {}
        for p in sorted(groups[key]):
            for line in p.open(encoding="utf-8"):
                if not line.strip():
                    continue
                r = json.loads(line)
                idx = int(str(r["custom_id"]).split("_")[0])
                if idx not in got:
                    got[idx] = r["body"]["messages"][-1]["content"]
        if len(got) > len(best):
            best = got
    return best


def split_p0(content: str):
    if not content.startswith(HEAD):
        raise ValueError("неожиданное начало запроса prompt0")
    i = content.index(MID)
    j = content.rindex(TAIL0)
    return content[len(HEAD):i], content[i + len(MID):j]


def extract_template(contents: dict, codes: dict):
    block = lambda a, b: HEAD + a + MID + b + "}"
    for idx in sorted(contents):
        c1, c2 = codes.get(idx, (None, None))
        if c1 is None or c1 == c2:
            continue
        text = contents[idx]
        b = block(c1, c2)
        if text.count(b) == 1:
            tpl = text.replace(b, block("<<CODE1>>", "<<CODE2>>"))
            ok = sum(1 for k in list(sorted(contents))[:200] if k in codes and
                     tpl.replace("<<CODE1>>", codes[k][0], 1).replace("<<CODE2>>", codes[k][1], 1) == contents[k])
            return tpl, ok, min(200, len(contents))
    return None, 0, 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True, help="папка LLM4CCD")
    ap.add_argument("--out", type=Path, default=Path("data"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    bf = a.root / "batchFiles"
    from llm_clone_judge.similarity import lexical_similarity, similarity_bin

    java_codes = None
    for ds, (name, lang) in SETS.items():
        tc_path = a.root / f"{ds}testCase.json"
        if not tc_path.exists():
            print(f"{ds}: нет {tc_path.name}, пропуск")
            continue
        cases = json.loads(tc_path.read_text(encoding="utf-8"))
        contents = batch_contents(bf, ds, 0)
        codes = {}
        for idx, text in contents.items():
            try:
                codes[idx] = split_p0(text)
            except ValueError:
                pass
        n_ok = 0
        with (a.out / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for i, c in enumerate(cases):
                if i not in codes:
                    continue
                c1, c2 = codes[i]
                f.write(json.dumps({"id": str(i), "code1": c1, "code2": c2, "label": bool(int(c["ifClone"])),
                                    "language": lang, "dataset": name,
                                    "similarity": float(c["LCSSim"])}, ensure_ascii=False) + "\n")
                n_ok += 1
        # проверка соответствия порядка: наша схожесть должна коррелировать с LCSSim авторов
        sample = [i for i in range(len(cases)) if i in codes][:150]
        ours = [lexical_similarity(*codes[i], lang) for i in sample]
        theirs = [float(cases[i]["LCSSim"]) for i in sample]
        corr = statistics.correlation(ours, theirs) if len(sample) > 2 else float("nan")
        bins = Counter((similarity_bin(float(c["LCSSim"])), bool(int(c["ifClone"]))) for c in cases)
        print(f"{ds:16s} -> {a.out / (name + '.jsonl')}: {n_ok}/{len(cases)} пар с кодом; "
              f"клонов {sum(int(c['ifClone']) for c in cases)}; корреляция нашей схожести с LCSSim = {corr:.2f}")
        print("   диапазоны (диапазон, клон): " + ", ".join(f"{k}:{v}" for k, v in sorted(bins.items())))
        if ds == "Java-random":
            java_codes = codes

    if java_codes:
        tpls = {}
        for pid, num in AUTHOR_IDS.items():
            contents = batch_contents(bf, "Java-random", num)
            tpl, ok, total = extract_template(contents, java_codes)
            if tpl:
                tpls[pid] = tpl
                print(f"{pid} (prompt{num}): шаблон извлечён, точно воспроизводит {ok}/{total} запросов авторов")
            else:
                print(f"{pid} (prompt{num}): шаблон извлечь не удалось, останется встроенный")
        (a.out / "prompts_authors.json").write_text(json.dumps(tpls, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"шаблоны -> {a.out / 'prompts_authors.json'}")


if __name__ == "__main__":
    main()
