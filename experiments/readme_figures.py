"""Figures for the README, drawn from experiments/results (no training needed).

Each figure is written twice, for GitHub's light and dark themes:
docs/img/<name>-light.png and docs/img/<name>-dark.png.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter

from distill_trace import triggers_needed

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "experiments" / "results"
OUT = ROOT / "docs" / "img"

THEMES = {
    "light": {
        "bg": "#ffffff",
        "ink": "#1f2328",
        "ink2": "#59636e",
        "grid": "#eaecef",
        "axis": "#c2c7ce",
        "band": "#f3f6fa",
        "swap": "#257de0",
        "dominant": "#f47230",
        "innocent": "#9aa3ad",
        "empty": "#d8dde3",
    },
    "dark": {
        "bg": "#0d1117",
        "ink": "#e6edf3",
        "ink2": "#9198a1",
        "grid": "#21262d",
        "axis": "#3d444d",
        "band": "#161b22",
        "swap": "#338ced",
        "dominant": "#e76624",
        "innocent": "#6e7681",
        "empty": "#30363d",
    },
}
CHANCE = 1 / 9


def rows(name: str) -> list[dict]:
    with open(RESULTS / name, newline="") as f:
        return list(csv.DictReader(f))


def setup(t: dict) -> None:
    names = {f.name for f in font_manager.fontManager.ttflist}
    mpl.rcParams.update(
        {
            "font.family": "Inter" if "Inter" in names else "DejaVu Sans",
            "font.size": 11,
            "figure.facecolor": t["bg"],
            "axes.facecolor": t["bg"],
            "savefig.facecolor": t["bg"],
            "text.color": t["ink"],
            "axes.labelcolor": t["ink2"],
            "xtick.color": t["ink2"],
            "ytick.color": t["ink"],
            "axes.edgecolor": t["axis"],
            "xtick.major.size": 0,
            "ytick.major.size": 0,
        }
    )


def titles(fig, t: dict, title: str, sub: str) -> None:
    fig.text(0.02, 0.965, title, fontsize=16, fontweight="semibold", va="top", color=t["ink"])
    fig.text(0.02, 0.905, sub, fontsize=11, va="top", color=t["ink2"])


def pct_axis(ax, t: dict, top: float = 1.0) -> None:
    ax.set_xlim(0, top)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.0%}"))
    ax.grid(axis="x", color=t["grid"], linewidth=1)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(t["axis"])


def chance_line(ax, t: dict, y: float, label: str = "independent model (chance)") -> None:
    ax.axvline(CHANCE, color=t["ink2"], linestyle=(0, (4, 3)), linewidth=1.2, zorder=1)
    ax.text(CHANCE + 0.008, y, label, color=t["ink2"], fontsize=9.5, va="bottom")


def save(fig, name: str, mode: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}-{mode}.png", dpi=160)
    plt.close(fig)


# ------------------------------------------------------------------ inheritance (E1)
E1_ROWS = [
    ("No augmentation", {"cfg_augment": "0.0"}),
    ("Light augmentation (0.5)", {"cfg_augment": "0.5"}),
    ("Twice the epochs (120)", {"cfg_epochs": "120"}),
    ("Sharp targets (T = 1)", {"cfg_temperature": "1.0"}),
    ("Cross-entropy weight 1", {"cfg_hard_weight": "1.0"}),
    ("Course attack (baseline)", {}),
    ("Soft targets only", {"cfg_hard_weight": "0.0"}),
    ("1,000 queries", {"budget": "1000"}),
    ("250 queries", {"budget": "250"}),
    ("Very soft targets (T = 10)", {"cfg_temperature": "10.0"}),
    ("MLP student", {"cfg_arch": "mlp"}),
    ("Strong augmentation (1.5)", {"cfg_augment": "1.5"}),
    ("Augmentation 2.0", {"cfg_augment": "2.0"}),
    ("Half the epochs (30)", {"cfg_epochs": "30"}),
    ("Quarter of the epochs (15)", {"cfg_epochs": "15"}),
]
VARIED = ("cfg_epochs", "cfg_temperature", "cfg_hard_weight", "cfg_arch", "budget")


def e1_runs() -> dict:
    """Runs per recipe and mode, at the 5% marking rate."""
    out = defaultdict(list)
    for r in rows("e1_watermark.csv"):
        if r["rate"] != "0.05":
            continue
        for label, cond in E1_ROWS:
            want = {"cfg_augment": "1.0", **{k: "" for k in VARIED}, **cond}
            if all(r[k] == v for k, v in want.items()):
                out[(label, r["mode"])].append(r)
    return out


def fig_inheritance(t: dict, mode: str) -> None:
    runs = e1_runs()
    order = sorted(
        (label for label, _ in E1_ROWS),
        key=lambda lb: -mean(float(r["match_rate"]) for r in runs[(lb, "swap")]),
    )
    fig = plt.figure(figsize=(10.5, 7.4))
    titles(
        fig,
        t,
        "What a stolen copy inherits from a watermarked API",
        "Share of planted labels each copy repeats. One dot per training run, five seeds per "
        "recipe, 5% of queries marked.",
    )
    ax = fig.add_axes([0.255, 0.085, 0.565, 0.73])
    pct_axis(ax, t)
    ax.set_xlim(-0.02, 1.02)
    n = len(order)
    ys = {lb: n - 1 - i for i, lb in enumerate(order)}
    base = ys["Course attack (baseline)"]
    ax.axhspan(base - 0.48, base + 0.48, color=t["band"], zorder=0, linewidth=0)
    for lb, y in ys.items():
        for m, dy in (("dominant", 0.17), ("swap", -0.17)):
            rr = runs[(lb, m)]
            xs = [float(r["match_rate"]) for r in rr]
            ax.scatter(
                xs, [y + dy] * len(xs), s=34, color=t[m], edgecolor=t["bg"], linewidth=1.2, zorder=3
            )
            ax.plot(
                [mean(xs)] * 2,
                [y + dy - 0.15, y + dy + 0.15],
                color=t[m],
                linewidth=2.4,
                solid_capstyle="round",
                zorder=4,
            )
            caught = sum(r["detected"] == "True" for r in rr)
            col = 1.06 if m == "dominant" else 1.16
            ax.text(
                col,
                y,
                f"{caught}/5",
                transform=ax.get_yaxis_transform(),
                ha="center",
                va="center",
                color=t["ink"] if caught else t["ink2"],
                fontsize=10.5,
                fontweight="semibold" if caught == 5 else "normal",
            )
    ax.set_yticks(list(ys.values()), list(ys.keys()))
    for lbl in ax.get_yticklabels():
        if lbl.get_text().startswith("Course"):
            lbl.set_fontweight("semibold")
    ax.set_ylim(-0.7, n - 0.3)
    chance_line(ax, t, n - 0.55)
    for m, col in (("dominant", 1.06), ("swap", 1.16)):
        ax.text(
            col,
            n - 0.15,
            m.capitalize(),
            transform=ax.get_yaxis_transform(),
            ha="center",
            va="bottom",
            color=t["ink2"],
            fontsize=9.5,
        )
    for i, m in enumerate(("dominant", "swap")):
        ax.scatter([0.45 + i * 0.26], [n + 0.25], s=34, color=t[m], clip_on=False)
        ax.text(
            0.45 + i * 0.26 + 0.018,
            n + 0.25,
            f"{m.capitalize()} mode",
            va="center",
            fontsize=10,
            color=t["ink"],
        )
    ax.text(
        1.11,
        n + 0.42,
        "Copies caught",
        transform=ax.get_yaxis_transform(),
        ha="center",
        va="bottom",
        color=t["ink"],
        fontsize=10,
        fontweight="semibold",
    )
    ax.set_xlabel("Planted labels repeated by the copy (tick: mean of five runs)")
    save(fig, "inheritance", mode)


# ------------------------------------------------------------------ fingerprints vs watermark (E2)
GROUPS = [
    ("copy", "Distilled from your API", True),
    ("mlp", "Your design, own data", False),
    ("copier", "Copied someone else's model", False),
    ("cnn", "Attacker's design, own data", False),
]


def fig_false_accusations(t: dict, mode: str) -> None:
    fp = [r for r in rows("e2_fingerprints.csv") if r["refs"].startswith("same-family")]
    fig = plt.figure(figsize=(10.5, 4.7))
    titles(
        fig,
        t,
        "Look-alikes fool fingerprints, not the keyed watermark",
        "Innocent models built like yours share your mistakes more often than real copies do. "
        "No watermark flags on held-out models.",
    )
    left = fig.add_axes([0.235, 0.12, 0.34, 0.6])
    right = fig.add_axes([0.66, 0.12, 0.32, 0.6])
    for ax in (left, right):
        pct_axis(ax, t, 0.8 if ax is left else 1.0)
    ylab = [g[1] for g in GROUPS]
    for i, (fam, _, is_copy) in enumerate(GROUPS):
        y = len(GROUPS) - 1 - i
        xs = [float(r["shared_rate"]) for r in fp if r["family"] == fam]
        c = t["swap"] if is_copy else t["innocent"]
        left.scatter(xs, [y] * len(xs), s=40, color=c, edgecolor=t["bg"], linewidth=1.2, zorder=3)
        left.plot(
            [mean(xs)] * 2,
            [y - 0.22, y + 0.22],
            color=c,
            linewidth=2.6,
            zorder=4,
            solid_capstyle="round",
        )
        left.text(
            mean(xs),
            y + 0.3,
            f"{mean(xs):.0%}",
            ha="center",
            va="bottom",
            fontsize=9.5,
            color=t["ink"],
        )
    left.set_yticks(range(len(GROUPS) - 1, -1, -1), ylab)
    left.set_ylim(-0.6, len(GROUPS) - 0.2)
    left.set_title(
        "Natural fingerprint\nshare of your model's mistakes repeated",
        loc="left",
        fontsize=10.5,
        color=t["ink"],
        pad=10,
    )

    w = [r for r in rows("e1_watermark.csv") if r["rate"] == "0.05"]
    copies = [float(r["match_rate"]) for r in w]
    panel = [float(r["panel_mean_rate"]) for r in w]
    for y, xs, c, lab in (
        (1, copies, t["swap"], "Copies (all 180 runs)"),
        (0, panel, t["innocent"], "Innocent reference models"),
    ):
        right.scatter(xs, [y] * len(xs), s=16, color=c, alpha=0.55, linewidth=0, zorder=3)
        right.plot(
            [mean(xs)] * 2,
            [y - 0.22, y + 0.22],
            color=c,
            linewidth=2.6,
            zorder=4,
            solid_capstyle="round",
        )
        right.text(
            mean(xs),
            y + 0.3,
            f"{mean(xs):.0%}",
            ha="center",
            va="bottom",
            fontsize=9.5,
            color=t["ink"],
        )
    right.set_yticks([1, 0], ["All 180\ncopies", "Innocent\npanel"])
    right.set_ylim(-0.9, 1.7)
    chance_line(right, t, 1.45, "chance")
    right.set_title(
        "Keyed watermark\nshare of planted labels repeated",
        loc="left",
        fontsize=10.5,
        color=t["ink"],
        pad=10,
    )
    right.text(
        1.0,
        -0.78,
        "0/19 flagged across 30 distinct sets",
        ha="right",
        va="bottom",
        fontsize=10,
        fontweight="semibold",
        color=t["ink"],
    )
    save(fig, "false-accusations", mode)


# ------------------------------------------------------------------ countermeasures (E3, E5)
E3_ROWS = [
    ("None (course attack)", "e1", {}),
    ("Drop flat-tailed answers", "e3", {"filter": "flat_tail"}),
    ("Loss filter, 10%", "e3", {"cfg_filter_fraction": "0.1"}),
    ("Loss filter, 20%", "e3", {"cfg_filter_fraction": "0.2"}),
    ("Augmentation 2.0 + 120 epochs", "e3", {"cfg_augment": "2.0", "cfg_epochs": "120"}),
    ("Augmentation 2.0 + CE weight 1", "e3", {"cfg_augment": "2.0", "cfg_hard_weight": "1.0"}),
    ("Output temperature 16", "e3", {"cfg_output_temperature": "16.0"}),
]
E3_KEYS = (
    "filter",
    "cfg_augment",
    "cfg_filter_fraction",
    "cfg_epochs",
    "cfg_hard_weight",
    "cfg_output_temperature",
)


def dots(
    ax, t: dict, x: float, y: float, hits: list[bool], color: str, step: float, size: float = 70
) -> None:
    for i, h in enumerate(sorted(hits, reverse=True)):
        ax.scatter(
            [x + (i - 2) * step],
            [y],
            s=size,
            color=color if h else t["empty"],
            zorder=3,
            linewidth=0,
        )


def fig_countermeasures(t: dict, mode: str) -> None:
    e1 = [
        r
        for r in rows("e1_watermark.csv")
        if r["rate"] == "0.05" and r["cfg_augment"] == "1.0" and all(r[k] == "" for k in VARIED)
    ]
    e3 = rows("e3_watermark.csv")
    e5 = rows("e5_rows.csv")
    fig = plt.figure(figsize=(10.5, 5.6))
    titles(
        fig,
        t,
        "What an attacker who knows about the watermark can do",
        "Each dot is one copy (five seeds); filled means caught at p < 0.01.",
    )
    a = fig.add_axes([0.27, 0.06, 0.29, 0.72])
    b = fig.add_axes([0.62, 0.46, 0.37, 0.32])
    for ax in (a, b):
        ax.axis("off")
    n = len(E3_ROWS)
    for i, (label, src, cond) in enumerate(E3_ROWS):
        y = n - 1 - i
        for m, x in (("dominant", 0), ("swap", 1)):
            if src == "e1":
                rr = [r for r in e1 if r["mode"] == m]
            else:
                want = {"cfg_augment": "1.0", **{k: "" for k in E3_KEYS if k != "cfg_augment"}}
                want.update(cond)
                rr = [r for r in e3 if r["mode"] == m and all(r[k] == v for k, v in want.items())]
            dots(a, t, x, y, [r["detected"] == "True" for r in rr], t[m], 0.13)
        a.text(-0.42, y, label, ha="right", va="center", fontsize=10.5, color=t["ink"])
    for m, x in (("dominant", 0), ("swap", 1)):
        a.text(
            x, n - 0.25, m.capitalize(), ha="center", va="bottom", fontsize=10.5, color=t["ink2"]
        )
    a.set_xlim(-0.45, 1.4)
    a.set_ylim(-0.5, n + 0.2)
    a.text(
        -1.95,
        n + 0.55,
        "Filtering and retraining  (5% marked)",
        fontsize=11,
        fontweight="semibold",
        color=t["ink"],
        va="bottom",
    )

    cols = (
        ("flip", "Random\nflips", t["innocent"]),
        ("keyed-dominant", "Keyed\ndominant", t["dominant"]),
        ("keyed-swap", "Keyed\nswap", t["swap"]),
    )
    for j, (req, label) in enumerate((("1", "Asked once"), ("3", "Asked 3 times"))):
        y = 1 - j
        for x, (d, _, c) in enumerate(cols):
            rr = [r for r in e5 if r["defence"] == d and r["requery"] == req]
            dots(b, t, x, y, [r["detected"] == "True" for r in rr], c, 0.14, 48)
        b.text(-0.5, y, label, ha="right", va="center", fontsize=10.5, color=t["ink"])
    for x, (_, label, _) in enumerate(cols):
        b.text(x, 1.45, label, ha="center", va="bottom", fontsize=10, color=t["ink2"])
    b.set_xlim(-1.45, 2.4)
    b.set_ylim(-0.5, 2.1)
    b.text(
        -1.45,
        2.35,
        "Asking each input several times  (9% marked)",
        fontsize=11,
        fontweight="semibold",
        color=t["ink"],
        va="bottom",
    )
    fig.text(
        0.585,
        0.36,
        "Random flips change from one ask to the next, so the\n"
        "attacker spots and averages them away; keyed marks\n"
        "vary on 0.8% of inputs under the cap.\n\n"
        "Loss filtering removes both modes at no cost in\n"
        "agreement: the watermark is evidence against careless\n"
        "copies, not a lock.",
        fontsize=10,
        color=t["ink2"],
        va="top",
        linespacing=1.4,
    )
    save(fig, "countermeasures", mode)


# ------------------------------------------------------------------ planning (E4)
def fig_plan(t: dict, mode: str) -> None:
    fig = plt.figure(figsize=(10.5, 4.6))
    titles(
        fig,
        t,
        "How many triggers a verdict needs",
        "Minimum independent triggers for 80% power at p < 0.01 (distill-trace plan).",
    )
    ax = fig.add_axes([0.08, 0.15, 0.74, 0.62])
    hs = [h / 100 for h in range(16, 100)]
    for null, c, name in (
        (1 / 9, t["swap"], "null 11.1% (chance, 10 classes)"),
        (0.15, t["dominant"], "null 15% (a stricter reference bound)"),
    ):
        pts = [(h, triggers_needed(h, null, 0.01, 100_000)) for h in hs if h > null]
        pts = [(h, n) for h, n in pts if n is not None]
        ax.plot(
            [p[0] for p in pts],
            [p[1] for p in pts],
            color=c,
            linewidth=2.2,
            solid_capstyle="round",
            drawstyle="steps-post",
        )
        ax.plot([], [], color=c, linewidth=2.2, label=name)
    ax.set_yscale("log")
    ax.set_ylim(2, 20000)
    ax.set_yticks(
        [3, 10, 30, 100, 300, 1000, 3000, 10000], ["3", "10", "30", "100", "300", "1k", "3k", "10k"]
    )
    ax.minorticks_off()
    ax.set_xlim(0.1, 1.0)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.0%}"))
    ax.grid(color=t["grid"], linewidth=1)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(t["axis"])
    ax.tick_params(axis="y", colors=t["ink2"])
    ax.axvspan(0.376, 0.442, color=t["band"], zorder=0)
    ax.text(
        0.409,
        6000,
        "course attack\n38 to 44%",
        ha="center",
        va="center",
        fontsize=9.5,
        color=t["ink2"],
    )
    ax.axvspan(0.8, 1.0, color=t["band"], zorder=0)
    ax.text(
        0.9,
        6000,
        "memorising copies\n(no augmentation)",
        ha="center",
        va="center",
        fontsize=9.5,
        color=t["ink2"],
    )
    ax.set_xlabel("Planted labels the copy repeats")
    ax.set_ylabel("Triggers needed")
    leg = ax.legend(
        loc="upper left", bbox_to_anchor=(0.47, 0.8), frameon=False, fontsize=10, handlelength=1.8
    )
    for txt in leg.get_texts():
        txt.set_color(t["ink"])
    fig.text(
        0.84,
        0.62,
        "A copy that repeats\n30% needs 44\ntriggers: at a 5%\nmarking rate, about\n"
        "880 queries. The\ncourse gives the\nattacker 500.",
        fontsize=10,
        color=t["ink2"],
        va="top",
        linespacing=1.45,
    )
    save(fig, "plan", mode)


def main() -> None:
    for mode, t in THEMES.items():
        setup(t)
        fig_inheritance(t, mode)
        fig_false_accusations(t, mode)
        fig_countermeasures(t, mode)
        fig_plan(t, mode)
    print(f"wrote {len(list(OUT.glob('*.png')))} files to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
