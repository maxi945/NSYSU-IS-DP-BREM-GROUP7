"""
(group7) Figures and tables for the 12/23 report: Figure 3 / 4 / 5 and Table 3 / 4 / 5 on MNIST.

Reads every results/*/*.p, identifies each run by the parameters stored inside the file (not by its
file name, so different naming styles work), and writes
    results/figures/fig{3,4,5}_ours.png      our results only, same layout for every figure, y axis 0..1
    results/figures/fig{3,4,5}_compare.png   ours (solid) + paper (dashed, hollow markers), same colors
    results/summary/fig{3,4,5}_compare.csv   paper / ours / difference for every point
    results/summary/comparison_all.csv       all figure points in one file (for the overall comparison table)
    results/summary/table{4,5}.csv, .md      our MNIST tables next to the paper's (FEMNIST / CIFAR-10) tables
    results/summary/table3.md                if results/table3/table3.csv exists (scripts/bench_table3.py)
    results/summary/all_runs.csv             one line per .p file
and prints which points are still missing.

Colors are fixed for the whole group: DP-BREM blue, DP-FedSGD orange, DP-LFH aqua (with a distinct marker
each). In Figure 5 the color is the malicious fraction (light blue 20%, dark blue 30%).

The .p files are pickles. This script only lets them build argparse.Namespace and numpy arrays and refuses
anything else, so a file from someone else cannot run code when it is loaded.

Usage (repo root):
    python scripts/plot.py
    python scripts/plot.py --results results --out results
"""
import argparse
import csv
import glob
import os
import pickle
import sys
from collections import defaultdict

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from read_result import method_name  # noqa: E402

METHODS = ["DP-BREM", "DP-FedSGD", "DP-LFH"]
COLOR = {"DP-BREM": "#257de0", "DP-FedSGD": "#f47230", "DP-LFH": "#00b894"}
MARKER = {"DP-BREM": "o", "DP-FedSGD": "s", "DP-LFH": "^"}
DB_COLOR = {30: "#1757ac", 20: "#6aabf1"}
DB_MARKER = {30: "o", 20: "s"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
ATTACKS = [("ipm", "IPM"), ("mtb", "MTB")]
EPS_SIGMA = {"1": 0.15, "3": 0.06, "8": 0.029, "inf": 0.0}
EPS_LABEL = {"1": "1", "3": "3", "8": "8", "inf": "∞"}
Q_SIGMA = {1.0: 0.06, 0.8: 0.049, 0.6: 0.038, 0.4: 0.028, 0.2: 0.0184}  # eps=3 for every q (privacy_calc.py)
SAME = 0.03  # |ours - paper| <= 0.03 counts as "consistent" (includes the error of reading values off the plots)

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "axes.edgecolor": "#999999",
    "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
})


class SafeUnpickler(pickle.Unpickler):
    ALLOWED = {
        ("argparse", "Namespace"), ("numpy", "ndarray"), ("numpy", "dtype"),
        ("numpy._core.multiarray", "_reconstruct"), ("numpy.core.multiarray", "_reconstruct"),
        ("numpy._core.multiarray", "scalar"), ("numpy.core.multiarray", "scalar"),
    }

    def find_class(self, module, name):
        if (module, name) in self.ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"refusing to load {module}.{name}")


def load_run(path):
    with open(path, "rb") as f:
        a, res = SafeUnpickler(f).load()
    t = np.asarray(res["t_list"]).astype(int)
    acc = np.asarray(res["test_acc"], dtype=float)
    last = t >= 0.9 * a.num_iters
    if not last.any():
        last[-1] = True
    return {
        "file": os.path.relpath(path, REPO), "method": method_name(a), "dataset": a.name_dataset,
        "attack": a.attack_type, "K": int(a.num_bad_clients), "sigma": round(float(a.noise_multiplier), 4),
        "R": float(a.max_record_grad_norm), "C": float(a.max_client_clip_norm), "q": float(a.client_selected_rate),
        "p": float(a.record_sampled_rate), "beta": float(a.client_momentum), "lr": float(a.learn_rate),
        "lrdecay": float(a.lr_decay_final_ratio), "n": int(a.num_clients), "T": int(a.num_iters),
        "runs": int(a.num_runs), "seed": getattr(a, "seed", None), "final_acc": round(float(acc[last].mean()), 4),
    }


class Results:
    def __init__(self, root):
        self.rows, self.groups = [], defaultdict(dict)
        for path in sorted(glob.glob(os.path.join(root, "*", "*.p"))):
            if os.sep + "smoke" + os.sep in path:
                continue
            try:
                r = load_run(path)
            except Exception as e:  # noqa: BLE001
                print(f"skip {path}: {e}")
                continue
            self.rows.append(r)
            if (r["dataset"], r["T"], r["n"], r["p"], r["lr"], r["lrdecay"]) != ("mnist", 1000, 100, 0.05, 0.1, 0.1):
                continue
            key = (r["method"], r["attack"], r["K"], r["sigma"], r["R"], r["C"], r["q"])
            if r["seed"] in self.groups[key]:
                print(f"note: {r['file']} repeats {self.groups[key][r['seed']]['file']} (same setting and seed), ignored")
                continue
            self.groups[key][r["seed"]] = r

    def get(self, method, attack, K, sigma, R=10.0, C=1.0, q=1.0):
        """mean final_acc over seeds, number of seeds, files; None if the point has not been run"""
        if attack in ("none", "no_attack") or K == 0:
            attack, K = "no_attack", 0
        runs = self.groups.get((method, attack, K, round(sigma, 4), float(R), float(C), float(q)))
        if not runs:
            return None
        accs = [r["final_acc"] for r in runs.values()]
        return float(np.mean(accs)), len(accs), ";".join(r["file"] for r in runs.values())


def read_paper(paper_dir, name):
    with open(os.path.join(paper_dir, name + ".csv"), encoding="utf-8") as f:
        return list(csv.DictReader(f))


def style(ax, title, xlabel):
    ax.set_title(title, loc="left", color=TEXT)
    ax.set_xlabel(xlabel)
    ax.set_ylim(0, 1)
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_line(ax, xs, ys, color, marker, label, paper=False):
    if not xs:
        return
    if paper:
        ax.plot(xs, ys, color=color, linestyle=(0, (4, 3)), linewidth=1.3, marker=marker, markersize=5,
                markerfacecolor="white", markeredgewidth=1.3, alpha=0.9, label=label)
    else:
        ax.plot(xs, ys, color=color, linewidth=2, marker=marker, markersize=6.5, markeredgecolor="white",
                markeredgewidth=1.2, label=label)


def finish(fig, axes, path, ncol):
    seen = {}  # one legend for the whole figure; a series missing from one panel still gets its entry
    for ax in axes.flat:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(lab, h)
    if seen:
        fig.legend(list(seen.values()), list(seen.keys()), loc="outside upper center", ncol=ncol, fontsize=8.5)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"wrote {os.path.relpath(path, REPO)}")


def seeds_text(ns):
    ns = [n for n in ns if n]
    if not ns:
        return "no runs yet"
    lo, hi = min(ns), max(ns)
    return f"{lo} seed" + ("s" if lo > 1 else "") if lo == hi else f"{lo}-{hi} seeds"


def compare_row(figure, setting, x, paper, got):
    ours = got[0] if got else None
    return {
        "figure": figure, "setting": setting, "x": x, "paper": paper,
        "ours": round(ours, 4) if ours is not None else "",
        "diff": round(ours - paper, 4) if ours is not None and paper is not None else "",
        "within_0.03": (abs(ours - paper) <= SAME) if ours is not None and paper is not None else "",
        "seeds": got[1] if got else 0, "files": got[2] if got else "",
    }


def write_csv(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {os.path.relpath(path, REPO)}")


# ---------------------------------------------------------------------------------------------------- figures

def figure3(res, paper, out, missing):
    P = {(r["attack"], r["method"], int(r["deltaB_pct"])): float(r["acc"]) for r in paper}
    rows = []
    for compare in (False, True):
        fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.5), sharey=True, layout="constrained", squeeze=False)
        for ax, (atk, name) in zip(axes[0], ATTACKS):
            ns = []
            for m in METHODS:
                xs, ys = [], []
                for d in (0, 10, 20, 30):
                    got = res.get(m, atk, d, 0.06)
                    if not compare:
                        rows.append(compare_row("Fig 3", f"{name}, {m}, eps=3", f"deltaB={d}%", P.get((atk, m, d)), got))
                        if got is None:
                            missing.append(f"Fig 3  {m:9s} {name} deltaB={d}%")
                    if got:
                        xs.append(d)
                        ys.append(got[0])
                        ns.append(got[1])
                plot_line(ax, xs, ys, COLOR[m], MARKER[m], m + (" (ours)" if compare else ""))
                if compare:
                    plot_line(ax, [0, 10, 20, 30], [P[(atk, m, d)] for d in (0, 10, 20, 30)], COLOR[m], MARKER[m],
                              m + " (paper)", paper=True)
            ax.set_xticks([0, 10, 20, 30])
            style(ax, f"{name} attack · MNIST · ε=3 · {seeds_text(ns)}", "Malicious clients δB (%)")
        axes[0][0].set_ylabel("Test accuracy")
        finish(fig, axes, os.path.join(out, "figures", f"fig3_{'compare' if compare else 'ours'}.png"), 3)
    write_csv(os.path.join(out, "summary", "fig3_compare.csv"), rows)
    return rows


def figure4(res, paper, out, missing):
    P = {(r["attack"], r["method"], r["eps"]): float(r["acc"]) for r in paper}
    eps_list = ["1", "3", "8", "inf"]
    rows = []
    for compare in (False, True):
        fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.5), sharey=True, layout="constrained", squeeze=False)
        for ax, (atk, name) in zip(axes[0], ATTACKS):
            ns = []
            for m in METHODS:
                xs, ys = [], []
                for i, e in enumerate(eps_list):
                    got = res.get(m, atk, 30, EPS_SIGMA[e])
                    note = ""
                    if got is None and m == "DP-LFH" and e == "inf":  # sigma=0: DP-LFH == DP-BREM (paper Sec. 6.2)
                        got = res.get("DP-BREM", atk, 30, 0.0)
                        note = " (= DP-BREM, sigma=0)"
                    if not compare:
                        rows.append(compare_row("Fig 4", f"{name}, {m}, deltaB=30%{note}", f"eps={e}", P.get((atk, m, e)), got))
                        if got is None:
                            missing.append(f"Fig 4  {m:9s} {name} eps={e}")
                    if got:
                        xs.append(i)
                        ys.append(got[0])
                        ns.append(got[1])
                plot_line(ax, xs, ys, COLOR[m], MARKER[m], m + (" (ours)" if compare else ""))
                if compare:
                    plot_line(ax, range(4), [P[(atk, m, e)] for e in eps_list], COLOR[m], MARKER[m], m + " (paper)", paper=True)
            ax.set_xticks(range(4), [EPS_LABEL[e] for e in eps_list])
            style(ax, f"{name} attack · MNIST · δB=30% · {seeds_text(ns)}", "Privacy budget ε")
        axes[0][0].set_ylabel("Test accuracy")
        finish(fig, axes, os.path.join(out, "figures", f"fig4_{'compare' if compare else 'ours'}.png"), 3)
    write_csv(os.path.join(out, "summary", "fig4_compare.csv"), rows)
    return rows


def figure5(res, paper, out, missing):
    P = {(r["attack"], r["eps"], int(r["deltaB_pct"]), int(r["R0"])): float(r["acc"]) for r in paper}
    R_list = [3, 5, 10, 15]
    rows = []
    for compare in (False, True):
        fig, axes = plt.subplots(2, 2, figsize=(8.6, 6.2), sharey=True, sharex=True, layout="constrained")
        for row_axes, e in zip(axes, ["1", "3"]):
            for ax, (atk, name) in zip(row_axes, ATTACKS):
                ns = []
                for d in (30, 20):
                    xs, ys = [], []
                    for R in R_list:
                        got = res.get("DP-BREM", atk, d, EPS_SIGMA[e], R=R)
                        if not compare:
                            rows.append(compare_row("Fig 5", f"{name}, DP-BREM, eps={e}, deltaB={d}%", f"R0={R}",
                                                    P.get((atk, e, d, R)), got))
                            if got is None:
                                missing.append(f"Fig 5  DP-BREM   {name} eps={e} deltaB={d}% R0={R}")
                        if got:
                            xs.append(R)
                            ys.append(got[0])
                            ns.append(got[1])
                    plot_line(ax, xs, ys, DB_COLOR[d], DB_MARKER[d], f"δB={d}%" + (" (ours)" if compare else ""))
                    if compare:
                        plot_line(ax, R_list, [P[(atk, e, d, R)] for R in R_list], DB_COLOR[d], DB_MARKER[d],
                                  f"δB={d}% (paper)", paper=True)
                ax.set_xticks(R_list)
                style(ax, f"{name} · DP-BREM · MNIST · ε={e} · {seeds_text(ns)}", "Record-level clipping bound R0" if e == "3" else "")
            row_axes[0].set_ylabel("Test accuracy")
        finish(fig, axes, os.path.join(out, "figures", f"fig5_{'compare' if compare else 'ours'}.png"), 4)
    write_csv(os.path.join(out, "summary", "fig5_compare.csv"), rows)
    return rows


# ---------------------------------------------------------------------------------------------------- tables

def fmt(v):
    return f"{v:.3f}" if v is not None else "–"


def md_row(label, vals):
    good = [v for v in vals if v is not None]
    best = max(good) if good else None
    return f"| {label} | " + " | ".join(f"**{fmt(v)}**" if v is not None and v == best else fmt(v) for v in vals) + " |"


def best_of(cols, vals):
    pairs = [(v, c) for c, v in zip(cols, vals) if v is not None]
    return max(pairs)[1] if pairs else ""


def table4(res, paper, out, missing):
    P = {(r["row"], float(r["C"])): float(r["acc"]) for r in paper}
    Cs = [0.5, 1.0, 2.0, 3.0, 4.0]
    spec = [("0%", "no_attack", 0), ("IPM 10%", "ipm", 10), ("IPM 20%", "ipm", 20), ("MTB 10%", "mtb", 10), ("MTB 20%", "mtb", 20)]
    rows, md = [], []
    head = "| δB | " + " | ".join(f"C={c:g}" for c in Cs) + " |"
    sep = "|---|" + "---|" * len(Cs)
    md += ["**Ours: MNIST, ε=3 (σ=0.06), DP-BREM, seed 1**（粗體為該列最佳；C=1 和 Figure 3 共用）", "", head, sep]
    for label, atk, K in spec:
        vals = []
        for c in Cs:
            got = res.get("DP-BREM", atk, K, 0.06, C=c)
            vals.append(got[0] if got else None)
            if got is None:
                missing.append(f"Table 4  DP-BREM {label} C={c:g}")
        pv = [P[(label, c)] for c in Cs]
        row = {"deltaB": label}
        row.update({f"ours_C{c:g}": (round(v, 4) if v is not None else "") for c, v in zip(Cs, vals)})
        row.update({"best_C_ours": best_of(Cs, vals), "best_C_paper_femnist": best_of(Cs, pv)})
        row.update({f"paper_femnist_C{c:g}": v for c, v in zip(Cs, pv)})
        rows.append(row)
        md.append(md_row(label, vals))
    md += ["", "**Paper: FEMNIST, ε=4（Table 4）**", "", head, sep]
    md += [md_row(label, [P[(label, c)] for c in Cs]) for label, _, _ in spec]
    md += ["", "| δB | best C (ours, MNIST) | best C (paper, FEMNIST) |", "|---|---|---|"]
    md += [f"| {r['deltaB']} | {r['best_C_ours']} | {r['best_C_paper_femnist']} |" for r in rows]
    write_csv(os.path.join(out, "summary", "table4.csv"), rows)
    write_md(os.path.join(out, "summary", "table4.md"), md)


def table5(res, paper, out, missing):
    P = {(int(r["deltaB_pct"]), float(r["q"])): float(r["acc"]) for r in paper}
    qs = [1.0, 0.8, 0.6, 0.4, 0.2]
    rows, md = [], []
    head = "| δB | " + " | ".join(f"q={q:g}" for q in qs) + " |"
    sep = "|---|" + "---|" * len(qs)
    md += ["**Ours: MNIST, ε=3, DP-BREM, MTB, seed 1**（σ 依 q 調整，使 ε 固定為 3；粗體為該列最佳；q=1 和 Figure 3 共用）", "",
           "| q | " + " | ".join(f"{q:g}" for q in qs) + " |", sep, "| σ | " + " | ".join(f"{Q_SIGMA[q]:g}" for q in qs) + " |", "",
           head, sep]
    for d in (0, 10, 20):
        vals = []
        for q in qs:
            got = res.get("DP-BREM", "mtb", d, Q_SIGMA[q], q=q)
            vals.append(got[0] if got else None)
            if got is None:
                missing.append(f"Table 5  DP-BREM MTB deltaB={d}% q={q:g} (sigma {Q_SIGMA[q]:g})")
        pv = [P[(d, q)] for q in qs]
        row = {"deltaB_pct": d}
        row.update({f"ours_q{q:g}": (round(v, 4) if v is not None else "") for q, v in zip(qs, vals)})
        row.update({"best_q_ours": best_of(qs, vals), "best_q_paper_cifar10": best_of(qs, pv)})
        row.update({f"paper_cifar10_q{q:g}": v for q, v in zip(qs, pv)})
        rows.append(row)
        md.append(md_row(f"{d}%", vals))
    md += ["", "**Paper: CIFAR-10, ε=2, MTB（Table 5）**", "", head, sep]
    md += [md_row(f"{d}%", [P[(d, q)] for q in qs]) for d in (0, 10, 20)]
    write_csv(os.path.join(out, "summary", "table5.csv"), rows)
    write_md(os.path.join(out, "summary", "table5.md"), md)


def table3(out):
    path = os.path.join(REPO, "results", "table3", "table3.csv")
    if not os.path.exists(path):
        return
    with open(path) as f:
        rows = list(csv.DictReader(f))
    names = list(dict.fromkeys(r["setting"] for r in rows))
    md = ["**Table 3：每輪每個 client 的執行時間（ms）。括號內是相對 Baseline 多出的百分比；上：我們（RTX 4050 Laptop），下：原文（Tesla P100）**", "",
          "| batch | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for b in dict.fromkeys(r["batch"] for r in rows):
        rr = [r for r in rows if r["batch"] == b]
        md.append(f"| {b} | " + " | ".join(f"{float(r['ms_per_client_round']):.2f} ({float(r['overhead_vs_baseline_pct']):+.1f}%)" for r in rr) + " |")
    md += ["", "| batch | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for b in dict.fromkeys(r["batch"] for r in rows):
        rr = [r for r in rows if r["batch"] == b]
        md.append(f"| {b} | " + " | ".join(f"{float(r['paper_ms']):.2f} ({float(r['paper_overhead_pct']):+.1f}%)" for r in rr) + " |")
    write_md(os.path.join(out, "summary", "table3.md"), md)


def write_md(path, lines):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {os.path.relpath(path, REPO)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(REPO, "results"))
    ap.add_argument("--paper", default=os.path.join(REPO, "paper_values"))
    ap.add_argument("--out", default=os.path.join(REPO, "results"))
    opt = ap.parse_args()

    res = Results(opt.results)
    print(f"loaded {len(res.rows)} result files")
    missing = []
    rows = figure3(res, read_paper(opt.paper, "fig3"), opt.out, missing)
    rows += figure4(res, read_paper(opt.paper, "fig4"), opt.out, missing)
    rows += figure5(res, read_paper(opt.paper, "fig5"), opt.out, missing)
    write_csv(os.path.join(opt.out, "summary", "comparison_all.csv"), rows)
    table4(res, read_paper(opt.paper, "table4"), opt.out, missing)
    table5(res, read_paper(opt.paper, "table5"), opt.out, missing)
    table3(opt.out)
    if res.rows:
        write_csv(os.path.join(opt.out, "summary", "all_runs.csv"), res.rows)
    print(f"\nmissing points: {len(missing)}")
    for m in missing:
        print("  " + m)


if __name__ == "__main__":
    main()
