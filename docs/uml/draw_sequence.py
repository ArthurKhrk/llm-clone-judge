"""Отрисовка диаграммы последовательности (аналог sequence.puml) средствами matplotlib."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

plt.rcParams["font.family"] = "DejaVu Sans"
C = "#3A4A6B"
parts = ["Пользователь", "CLI / API", "TwoStage\nDetector", "Similarity", "LLMJudge", "Prompts", "LLMClient", "Discriminator"]
X = [i * 1.6 for i in range(len(parts))]
msgs = [  # (from, to, text, return?)
    (0, 1, "judge(code1, code2, lang)", False),
    (1, 2, "detect(code1, code2, lang)", False),
    (2, 3, "lexical_similarity()", False),
    (3, 2, "sim", True),
    ("alt1",),
    (2, 1, "Verdict(source=lexical)", True),
    ("else",),
    (2, 4, "judge(code1, code2, lang)", False),
    (4, 5, "build_prompt(Pk, ...)", False),
    (5, 4, "prompt", True),
    ("loop_start",),
    (4, 6, "generate(prompt, T)", False),
    (6, 4, "текст ответа", True),
    (4, 7, "parse_answer(текст)", False),
    (7, 4, "yes / no / None", True),
    ("loop_end",),
    (4, 4, "aggregate(голоса)", False),
    (4, 2, "Verdict(source=llm)", True),
    (2, 1, "Verdict", True),
    ("alt_end",),
    (1, 0, "вердикт, схожесть, обоснование", True),
]
fig, ax = plt.subplots(figsize=(13, 9.5), dpi=200)
top, step = 0, 0.55
y = top - 1.0
ys = []
for m in msgs:
    ys.append(y)
    y -= step
bottom = y - 0.2
for x, p in zip(X, parts):
    ax.add_patch(FancyBboxPatch((x - 0.65, top - 0.45), 1.3, 0.6, boxstyle="round,pad=0.02", fc="#F4F6FA", ec=C))
    ax.text(x, top - 0.15, p, ha="center", va="center", fontsize=9)
    ax.plot([x, x], [top - 0.45, bottom], ls="--", color="#999999", lw=0.8)
frames = {}
for m, yy in zip(msgs, ys):
    if len(m) == 1:
        frames.setdefault(m[0], yy)
        continue
    a, b, t, ret = m
    if a == b:
        x = X[a]
        ax.plot([x, x + 0.4, x + 0.4, x + 0.03], [yy + 0.1, yy + 0.1, yy - 0.15, yy - 0.15], color=C, lw=1)
        ax.annotate("", (x + 0.03, yy - 0.15), (x + 0.1, yy - 0.15), arrowprops=dict(arrowstyle="->", color=C))
        ax.text(x + 0.45, yy, t, fontsize=8.5, va="center")
        continue
    ax.annotate("", (X[b], yy), (X[a], yy),
                arrowprops=dict(arrowstyle="->", color=C, lw=1, ls="--" if ret else "-"))
    ax.text((X[a] + X[b]) / 2, yy + 0.07, t, ha="center", va="bottom", fontsize=8.5)


def frame(y1, y2, x1, x2, label, divider=None, divider_label=None):
    ax.add_patch(Rectangle((x1, y2), x2 - x1, y1 - y2, fill=False, ec="#555555", lw=0.9))
    ax.text(x1 + 0.05, y1 - 0.05, label, fontsize=8.5, va="top", weight="bold",
            bbox=dict(fc="white", ec="#555555", lw=0.6))
    if divider is not None:
        ax.plot([x1, x2], [divider, divider], ls=":", color="#555555")
        ax.text(x1 + 0.05, divider - 0.05, divider_label, fontsize=8.5, va="top", style="italic")


frame(frames["alt1"] + 0.15, frames["alt_end"] + 0.15, X[1] - 0.4, X[7] + 0.75,
      "alt  [sim ≥ high или sim < low]", frames["else"] + 0.15, "[иначе — неоднозначная пара]")
frame(frames["loop_start"] + 0.15, frames["loop_end"] + 0.15, X[4] - 0.3, X[7] + 0.6, "loop  [n повторов]")
ax.set_xlim(-0.9, X[-1] + 0.9)
ax.set_ylim(bottom - 0.1, top + 0.5)
ax.axis("off")
ax.set_title("Диаграмма последовательности обработки пары фрагментов LLM-судьёй", fontsize=13)
plt.tight_layout()
plt.savefig("sequence.png", bbox_inches="tight")
