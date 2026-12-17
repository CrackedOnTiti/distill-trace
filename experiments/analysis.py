"""Statistics, tables and figures from the saved runs (no training here).

python analysis.py   ->  results/*.csv, results/summary.md, figures/*.pdf|png
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib as mpl
import numpy as np

import bench
import innocents
from distill_trace import _core
from runner import RESULTS, load_run, write_csv

mpl.use("Agg")
import matplotlib.pyplot as plt

FIG = Path(__file__).resolve().parent / "figures"
K = 10
ALPHA = 0.01
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
MODE_COLOUR = {"dominant": BLUE, "swap": ORANGE}

INN = {} if sys.argv[1:] == ["--plan"] else innocents.load()
PANEL = innocents.PANEL
HELD_OUT = [n for n in INN if n not in PANEL]


def rows(exp: str) -> list[dict]:
    path = RESULTS / f"{exp}.jsonl"
    if not path.exists():
        return []
    out = {}
    for line in path.read_text().splitlines():
        r = json.loads(line)
        if "error" not in r:
            out[r["key"]] = r
    return list(out.values())


def triggers(run: dict) -> tuple[np.ndarray, np.ndarray]:
    """Owner's trigger set: first marked answer for each distinct pool input."""
    idx, planted = run["idx"], run["planted"]
    seen, ti, tp = set(), [], []
    for i, p in zip(idx.tolist(), planted.tolist(), strict=True):
        if p >= 0 and i not in seen:
            seen.add(i)
            ti.append(i)
            tp.append(p)
    return np.array(ti, dtype=np.int64), np.array(tp, dtype=np.int64)


def wm_check(labels: np.ndarray, ti, tp, null="max") -> dict:
    refs = [INN[n]["pool"][ti].tolist() for n in PANEL]
    return json.loads(
        _core.verify_watermark(labels[ti].tolist(), tp.tolist(), K, refs, ALPHA, null)
    )


def watermark_rows(exp: str) -> list[dict]:
    out = []
    for r in rows(exp):
        if r.get("defence") == "none":
            continue
        run = load_run(exp, r["key"])
        ti, tp = triggers(run)
        if len(ti) == 0:
            continue
        ev = wm_check(run["pool_labels"], ti, tp)
        ev_chance = wm_check(run["pool_labels"], ti, tp, "chance")
        ev_ref = wm_check(run["pool_labels"], ti, tp, "reference")
        out.append(
            {
                **{k: v for k, v in r.items() if k not in ("exp",)},
                "n_triggers": len(ti),
                "matches": ev["matches"],
                "match_rate": ev["rate"],
                "null_rate": ev["null_rate"],
                "p_value": ev["p_value"],
                "detected": ev["positive"],
                "detected_chance_null": ev_chance["positive"],
                "detected_reference_null": ev_ref["positive"],
                "panel_mean_rate": float(np.mean(ev["reference_rates"]))
                if ev["reference_rates"]
                else 0,
            }
        )
    return out


def variant_name(r: dict) -> str:
    keys = [
        "cfg_augment",
        "cfg_epochs",
        "cfg_temperature",
        "cfg_hard_weight",
        "cfg_arch",
        "budget",
        "filter",
        "cfg_filter_fraction",
        "cfg_output_temperature",
    ]
    base = {"cfg_augment": 1.0}
    parts = [f"{k.replace('cfg_', '')}={r[k]}" for k in keys if k in r and base.get(k) != r[k]]
    return ", ".join(parts) or "base attack"


def summarise(wrows: list[dict], by) -> list[dict]:
    groups = defaultdict(list)
    for r in wrows:
        groups[by(r)].append(r)
    out = []
    for key, g in groups.items():
        out.append(
            {
                **dict(zip(("variant", "mode", "rate"), key, strict=False)),
                "runs": len(g),
                "agreement": round(float(np.mean([r["agreement"] for r in g])), 3),
                "triggers": round(float(np.mean([r["n_triggers"] for r in g])), 1),
                "match_rate": round(float(np.mean([r["match_rate"] for r in g])), 3),
                "match_rate_sd": round(float(np.std([r["match_rate"] for r in g])), 3),
                "median_p": float(np.median([r["p_value"] for r in g])),
                "detected": f"{sum(r['detected'] for r in g)}/{len(g)}",
            }
        )
    return out


# ------------------------------------------------------------------ E2: false accusations
def replay_e1(r):
    """Regenerate E1 probes without training a student. Assumes the frozen benchmark."""
    import common
    from runner import make_defence

    idx, _, answers = common.collect(
        common.make_api(make_defence(r)), bench.load()["pool_x"], r["n_queries"], seed=r["seed"]
    )
    original = bench.teacher_proba(bench.load()["pool_x"][idx]).argmax(1)
    labels = answers.argmax(1)
    changed = original != labels
    if changed.sum() != r["n_marked"]:
        raise ValueError(f"mark count differs for {r['key']}")
    return {"idx": idx, "planted": np.where(changed, labels, -1)}


def e2_watermark_fpr(wrows: list[dict], exp: str, replay=False, null="max") -> dict:
    """Every held-out innocent against every trigger set: how often is it accused?"""
    distinct = set()
    flagged = set()
    tests = pos = 0
    worst = 1.0
    for r in wrows:
        run = replay_e1(r) if replay else load_run(exp, r["key"])
        ti, tp = triggers(run)
        distinct.add(frozenset(zip(ti.tolist(), tp.tolist(), strict=True)))
        for n in HELD_OUT:
            ev = wm_check(INN[n]["pool"], ti, tp, null)
            tests += 1
            pos += ev["positive"]
            if ev["positive"]:
                flagged.add(n)
            worst = min(worst, ev["p_value"])
    return {
        "held_out_models": len(HELD_OUT),
        "models_ever_positive": len(flagged),
        "trigger_sets": len(wrows),
        "distinct_sets": len(distinct),
        "tests": tests,
        "false_positives": pos,
        "smallest_p": worst,
    }


def e2_fingerprints() -> list[dict]:
    b = bench.load()
    owner = bench.teacher_proba(b["test_x"]).argmax(1).tolist()
    truth = b["test_y"].tolist()
    copies = {}
    for r in rows("e1"):
        if r.get("defence") == "none":
            name = f"copy aug={r['cfg_augment']} s{r['seed']}"
            copies[name] = load_run("e1", r["key"])["test_labels"].tolist()
    configs = {
        "same-family refs (CNNs)": (["cnn0", "cnn1", "cnn2"], ["cnn3", "cnn4", "cnn5"]),
        "diverse refs": (
            ["cnn0", "cnn1", "mlp0", "mlp1", "copier0"],
            ["cnn2", "cnn3", "mlp2", "mlp3", "copier1"],
        ),
    }
    used = {n for s, c in configs.values() for n in s + c}
    negatives = {n: INN[n]["test"].tolist() for n in INN if n not in used}
    out = []
    for cname, (sel, cal) in configs.items():
        refs_all = [INN[n]["test"].tolist() for n in sel + cal]
        sel_l = [INN[n]["test"].tolist() for n in sel]
        cal_l = [INN[n]["test"].tolist() for n in cal]
        for sname, labels, truth_pos in [(n, v, True) for n, v in copies.items()] + [
            (n, v, False) for n, v in negatives.items()
        ]:
            se = json.loads(_core.shared_errors(owner, labels, refs_all, truth, ALPHA))
            idi = json.loads(_core.idiosyncrasy(owner, labels, sel_l, cal_l, ALPHA, 0.5))
            fam = "copy" if truth_pos else sname.rstrip("0123456789")
            out.append(
                {
                    "refs": cname,
                    "suspect": sname,
                    "family": fam,
                    "is_copy": truth_pos,
                    "shared_rate": se["rate"],
                    "shared_p": se["p_value"],
                    "shared_positive": se["positive"],
                    "idio_probes": idi["n_probes"],
                    "idio_rate": idi["rate"],
                    "idio_p": idi["p_value"],
                    "idio_positive": idi["positive"],
                }
            )
    return out


def confusion(fp_rows, method):
    out = []
    for refs in dict.fromkeys(r["refs"] for r in fp_rows):
        for fam in dict.fromkeys(r["family"] for r in fp_rows):
            g = [r for r in fp_rows if r["refs"] == refs and r["family"] == fam]
            out.append(
                {
                    "method": method,
                    "refs": refs,
                    "suspects": fam,
                    "n": len(g),
                    "flagged": sum(r[f"{method}_positive"] for r in g),
                    "mean_rate": round(float(np.mean([r[f"{method}_rate"] for r in g])), 3),
                }
            )
    return out


# ------------------------------------------------------------------ E4: how many triggers
def e4_power(wrows: list[dict], exp: str) -> list[dict]:
    rng = np.random.default_rng(0)
    out = []
    base = [r for r in wrows if variant_name(r) == "base attack" and r["rate"] == 0.05]
    for r in base:
        run = load_run(exp, r["key"])
        ti, tp = triggers(run)
        hit = run["pool_labels"][ti] == tp
        null = r["null_rate"]
        for n in range(2, len(ti) + 1, 2):
            ps = []
            for _ in range(50):
                sub = rng.choice(len(ti), n, replace=False)
                ps.append(_core.binom_sf(int(hit[sub].sum()), n, null))
            out.append(
                {
                    "mode": r["mode"],
                    "seed": r["seed"],
                    "n": n,
                    "median_p": float(np.median(ps)),
                    "power": float(np.mean(np.array(ps) < ALPHA)),
                }
            )
    return out


def e4_plan_table() -> list[dict]:
    out = []
    for hit in (0.2, 0.3, 0.5, 0.8, 1.0):
        for null in (1 / 9, 0.15):
            n, c = _core.trigger_plan(hit, null, ALPHA, 0.8)
            row = {
                "repeat_rate": hit,
                "null": null,
                "power_target": 0.8,
                "triggers": n,
                "critical": c,
            }
            for rate in (0.01, 0.05, 0.09):
                row[f"queries_at_{rate}"] = None if n is None else int(np.ceil(n / rate))
            out.append(row)
    return out


# ------------------------------------------------------------------ E5: random flips
def e5_rows() -> list[dict]:
    teacher = bench.teacher_proba(bench.load()["test_x"]).argmax(1)
    out = []
    for r in rows("e5"):
        run = load_run("e5", r["key"])
        ti, tp = triggers(run)
        ev = wm_check(run["pool_labels"], ti, tp)
        idx, planted = run["idx"], run["planted"]
        inconsistent = 0
        uniq = np.unique(idx)
        if r["requery"] > 1:
            for u in uniq:
                inconsistent += len(set(planted[idx == u].tolist())) > 1
        out.append(
            {
                "defence": r["defence"] + ("" if r["defence"] == "flip" else f"-{r['mode']}"),
                "requery": r["requery"],
                "seed": r["seed"],
                "agreement": float(np.mean(run["test_labels"] == teacher)),
                "answers_changed": float(np.mean(planted >= 0)),
                "triggers": len(ti),
                "matches": ev["matches"],
                "null_rate": ev["null_rate"],
                "match_rate": ev["rate"],
                "p_value": ev["p_value"],
                "detected": ev["positive"],
                "inconsistent_inputs": inconsistent / len(uniq),
            }
        )
    return out


def group_mean(rws, keys, cols):
    g = defaultdict(list)
    for r in rws:
        g[tuple(r[k] for k in keys)].append(r)
    out = []
    for k, v in g.items():
        row = dict(zip(keys, k, strict=True))
        row["runs"] = len(v)
        for c in cols:
            vals = [float(x[c]) for x in v]
            row[c] = float(np.median(vals)) if c == "p_value" else round(float(np.mean(vals)), 4)
        out.append(row)
    return out


# ------------------------------------------------------------------ figures
def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=7)
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def fig_survival(wrows):
    panels = [
        ("cfg_augment", "augmentation strength", [0.0, 0.5, 1.0, 1.5, 2.0]),
        ("cfg_epochs", "epochs", [15, 30, 60, 120]),
        ("budget", "query budget", [250, 500, 1000]),
        ("cfg_temperature", "KD temperature", [1.0, 4.0, 10.0]),
    ]
    defaults = {"cfg_augment": 1.0, "cfg_epochs": 60, "budget": 500, "cfg_temperature": 4.0}
    fig, axes = plt.subplots(1, 4, figsize=(7.16, 1.9), sharey=True)
    for ax, (k, label, xs) in zip(axes, panels, strict=True):
        for mode in ("dominant", "swap"):
            ys, lo, hi = [], [], []
            for x in xs:
                g = [
                    r["match_rate"]
                    for r in wrows
                    if r["rate"] == 0.05
                    and r["mode"] == mode
                    and variant_name(r) in ("base attack", f"{k.replace('cfg_', '')}={x}")
                    and r.get(k, defaults[k]) == x
                ]
                ys.append(np.mean(g))
                lo.append(np.min(g))
                hi.append(np.max(g))
            pos = np.arange(len(xs))
            ax.fill_between(pos, lo, hi, color=MODE_COLOUR[mode], alpha=0.12, lw=0)
            ax.plot(
                pos,
                ys,
                color=MODE_COLOUR[mode],
                lw=2,
                marker="o",
                ms=4,
                mec="white",
                mew=1,
                label=mode,
            )
        null = np.mean([r["null_rate"] for r in wrows])
        ax.axhline(null, color=INK2, lw=1, ls=(0, (3, 2)))
        ax.set_xticks(np.arange(len(xs)), [f"{x:g}" for x in xs])
        ax.set_xlabel(label, fontsize=7.5, color=INK)
        ax.set_ylim(0, 1.02)
        _style(ax)
    axes[0].set_ylabel("planted labels repeated", fontsize=7.5, color=INK)
    axes[0].text(0.05, null + 0.03, "null", fontsize=6.5, color=INK2)
    axes[-1].legend(frameon=False, fontsize=7, loc="upper right")
    fig.tight_layout(pad=0.3, w_pad=0.6)
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"survival.{ext}", dpi=200)
    plt.close(fig)


def fig_power(prow):
    """Detection power (share of random trigger subsets with p < alpha) vs subset size."""
    fig, ax = plt.subplots(figsize=(3.4, 2.0))
    for mode in ("dominant", "swap"):
        g = defaultdict(list)
        for r in prow:
            if r["mode"] == mode:
                g[r["n"]].append(r["power"])
        ns = sorted(n for n in g if len(g[n]) == 5)
        ys = [np.mean(g[n]) for n in ns]
        ax.plot(
            ns,
            ys,
            color=MODE_COLOUR[mode],
            lw=2,
            marker="o",
            ms=3.5,
            mec="white",
            mew=0.8,
            label=mode,
        )
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("triggers checked", fontsize=7.5, color=INK)
    ax.set_ylabel("share detected at alpha = 0.01", fontsize=7.5, color=INK)
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    _style(ax)
    fig.tight_layout(pad=0.3)
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"power.{ext}", dpi=200)
    plt.close(fig)


def md_table(rws, cols=None) -> str:
    if not rws:
        return "(no rows)\n"
    cols = cols or list(rws[0])

    def fmt(v):
        if isinstance(v, float):
            return f"{v:.2e}" if (v != 0 and abs(v) < 1e-3) else f"{v:.3g}"
        return str(v)

    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(fmt(r.get(c, "")) for c in cols) + " |" for r in rws]
    return "\n".join(lines) + "\n"


def plan_section():
    plan = e4_plan_table()
    write_csv(RESULTS / "e4_plan.csv", plan)
    lines = [
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{@{}ccccccc@{}}",
        r"\toprule",
        r"Repeat & Null & $n$ & $c$ & \multicolumn{3}{c}{Mean queries (rounded up)} \\",
        r"\cmidrule(l){5-7}",
        r"& & & & 1\% & 5\% & 9\% \\",
        r"\midrule",
    ]
    for r in plan:
        hit, null, _, n, c, *queries = r.values()
        if null == 0.15 and hit != 0.3:
            continue
        cells = [str(hit), "0.15" if null == 0.15 else "$1/9$", str(n), str(c)]
        cells.extend(f"{q:,}".replace(",", "{,}") for q in queries)
        lines.append(" & ".join(cells) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", ""])
    (RESULTS.parents[1] / "paper/e4_table.tex").write_text("\n".join(lines))
    return (
        "## E4 triggers needed\n\nTarget power under independent trials, p < 0.01. Query counts are rounded expectations for independent usable marks.\n\n"
        + md_table(plan)
    )


def main():
    FIG.mkdir(exist_ok=True)
    md = ["# Results (generated by analysis.py)\n"]

    w1 = watermark_rows("e1")
    write_csv(RESULTS / "e1_watermark.csv", w1)
    s1 = summarise([r for r in w1 if r["rate"] == 0.05], lambda r: (variant_name(r), r["mode"]))
    s1r = summarise(
        [r for r in w1 if variant_name(r) == "base attack"],
        lambda r: ("base attack", r["mode"], r["rate"]),
    )
    write_csv(RESULTS / "e1_summary.csv", s1 + s1r)
    md += ["## E1 survival (rate 0.05)\n", md_table(s1), "\n## E1 mark rate\n", md_table(s1r)]
    nulls = {
        k: sum(r[k] for r in w1)
        for k in ("detected_chance_null", "detected_reference_null", "detected")
    }
    md += [f"\nnull choice, detections out of {len(w1)}: {nulls}\n"]
    if w1:
        fig_survival(w1)

    fpr = e2_watermark_fpr(w1, "e1")
    md += [
        "\n## E2 watermark (repeated checks on the same held-out models)\n",
        json.dumps(fpr) + "\n",
    ]
    fp = e2_fingerprints()
    write_csv(RESULTS / "e2_fingerprints.csv", fp)
    conf = confusion(fp, "shared") + confusion(fp, "idio")
    write_csv(RESULTS / "e2_summary.csv", conf)
    md += ["\n## E2 fingerprints\n", md_table(conf)]

    w3 = watermark_rows("e3")
    write_csv(RESULTS / "e3_watermark.csv", w3)
    s3 = summarise(w3, lambda r: (variant_name(r), r["mode"]))
    drops = group_mean(
        [r for r in w3 if r.get("filter")], ["mode"], ["dropped", "dropped_marks", "n_marked"]
    )
    write_csv(RESULTS / "e3_summary.csv", s3)
    md += ["\n## E3 countermeasures\n", md_table(s3), "\nflat-tail filter\n", md_table(drops)]

    p4 = e4_power(w1, "e1")
    write_csv(RESULTS / "e4_power.csv", p4)
    if p4:
        fig_power(p4)
    md += ["\n", plan_section()]

    r5 = e5_rows()
    write_csv(RESULTS / "e5_rows.csv", r5)
    s5 = group_mean(
        r5,
        ["defence", "requery"],
        [
            "agreement",
            "answers_changed",
            "triggers",
            "match_rate",
            "p_value",
            "detected",
            "inconsistent_inputs",
        ],
    )
    write_csv(RESULTS / "e5_summary.csv", s5)
    md += ["\n## E5 random flips vs keyed\n", md_table(s5)]

    (RESULTS / "summary.md").write_text("".join(md))
    print("".join(md))


if __name__ == "__main__":
    if sys.argv[1:] == ["--replay-e2"]:
        keyed = [r for r in rows("e1") if r["defence"] == "keyed"]
        results = [
            {"null": null, **e2_watermark_fpr(keyed, "e1", replay=True, null=null)}
            for null in ("max", "reference")
        ]
        write_csv(RESULTS / "e2_replay.csv", results)
        print(results)
    elif sys.argv[1:] == ["--e5-only"]:
        write_csv(RESULTS / "e5_replication.csv", e5_rows())
    elif sys.argv[1:] == ["--plan"]:
        path = RESULTS / "summary.md"
        old = path.read_text()
        path.write_text(
            old[: old.index("## E4")] + plan_section() + "\n" + old[old.index("## E5") :]
        )
    else:
        main()
