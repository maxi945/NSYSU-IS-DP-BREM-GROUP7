"""
(group7) Figure 3 / Figure 5 / Table 4: paper vs ours, side by side, plus a per-point comparison CSV.

    python scripts/plot_compare.py                       # reads results/, writes report_figs/
    python scripts/plot_compare.py --T 10 --out report_figs_smoke   # compare short test runs instead

Final accuracy = mean test accuracy over evaluation points with t >= 0.9T (same as main.py / paper Sec. 6).
Missing result files are skipped (the point is simply not drawn and not listed).
"""
import argparse, csv, os, pickle, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import SIGMA, make_key, index_results
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IDX, TT = {}, 1000
PV = os.path.join(ROOT, "paper_values")
METHODS = [("dpbrem", "DP-BREM", "#1f77b4", "o"), ("dpfedsgd", "DP-FedSGD", "#ff7f0e", "d"), ("dplfh", "DP-LFH", "#8c564b", "X")]
ATTACKS = [("ipm", "IPM"), ("mtb", "MTB")]
TOL = 0.03   # paper values are read off the figure (+-0.02), so differences <= 0.03 count as consistent


def final_acc(path):
    if not os.path.exists(path):
        return None, None
    args, res = pickle.load(open(path, "rb"))
    t, a = np.asarray(res["t_list"]), np.asarray(res["test_acc"])
    m = t >= 0.9 * args.num_iters
    if not m.any():
        m[-1] = True
    return float(a[m].mean()), int(args.num_iters)


def rd(name):
    return list(csv.DictReader(open(os.path.join(PV, name))))


def get(method, attack, K, eps, R=10, C=1):
    """final accuracy of the run with these parameters (any file name), or (None, None)"""
    path = IDX.get(make_key(method, attack, K, SIGMA[eps], R, C, TT))
    return final_acc(path) if path else (None, None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--out", default="report_figs")
    ap.add_argument("--T", type=int, default=1000)
    a = ap.parse_args()
    global IDX, TT
    IDX, TT = index_results(os.path.join(ROOT, a.results_dir)), a.T
    OUT = os.path.join(ROOT, a.out)
    os.makedirs(OUT, exist_ok=True)
    rows, Ts = [], set()

    # ---------------- Figure 3 ----------------
    p3 = rd("fig3.csv")
    fig, ax = plt.subplots(2, 2, figsize=(9, 6), sharey=True)
    ours3 = {}
    for i, (atk, atk_name) in enumerate(ATTACKS):
        for key, name, col, mk in METHODS:
            xs = [0, 10, 20, 30]
            paper = [float(r["acc"]) for r in p3 if r["attack"] == atk and r["method"] == key]
            ax[i][0].plot(xs, paper, color=col, marker=mk, label=name)
            ys = []
            for dB in xs:
                v, T = get(key, "no_attack" if dB == 0 else atk, dB, 3)
                ys.append(v)
                if v is not None:
                    Ts.add(T)
                    ours3[(atk, key, dB)] = v
                    rows.append(["Fig3", f"{name}, {atk_name}", f"dB={dB}%", paper[xs.index(dB)], round(v, 4)])
            pts = [(x, y) for x, y in zip(xs, ys) if y is not None]
            if pts:
                ax[i][1].plot(*zip(*pts), color=col, marker=mk, label=name)
        ax[i][0].set_ylabel(f"{atk_name}\naccuracy")
    for j, t in enumerate(["Paper (read off Figure 3)", f"Ours (T={','.join(map(str, sorted(Ts))) or '?'})"]):
        ax[0][j].set_title(t)
    for j in range(2):
        ax[1][j].set_xlabel("Byzantine clients dB (%)"); ax[0][j].set_ylim(0, 1.0)
        for i in range(2):
            ax[i][j].set_xticks([0, 10, 20, 30]); ax[i][j].grid(alpha=.3)
    ax[0][0].legend(loc="lower left", fontsize=8)
    fig.suptitle("MNIST, eps=3: accuracy vs Byzantine fraction", y=1.0)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig3_paper_vs_ours.png"), dpi=200); plt.close(fig)

    # ranking check: at each dB>0, is the method order the same as in the paper?
    rank_ok = rank_n = 0
    for atk, _ in ATTACKS:
        for dB in (10, 20, 30):
            if all((atk, k, dB) in ours3 for k, *_ in METHODS):
                pa = {r["method"]: float(r["acc"]) for r in p3 if r["attack"] == atk and int(r["dB"]) == dB}
                order = lambda d: tuple(sorted(d, key=d.get, reverse=True))
                rank_n += 1
                rank_ok += order(pa) == order({k: ours3[(atk, k, dB)] for k, *_ in METHODS})

    # ---------------- Figure 5 ----------------
    p5 = rd("fig5.csv")
    fig, ax = plt.subplots(2, 2, figsize=(9, 6), sharey=True)
    sty = {(1, 30): ("#1f77b4", "-", "o"), (1, 20): ("#ff7f0e", "-", "d"), (3, 30): ("#1f77b4", "--", "o"), (3, 20): ("#ff7f0e", "--", "d")}
    best = {}
    for i, (atk, atk_name) in enumerate(ATTACKS):
        for (eps, K), (col, ls, mk) in sty.items():
            xs = [3, 5, 10, 15]
            paper = [float(r["acc"]) for r in p5 if r["attack"] == atk and int(r["eps"]) == eps and int(r["dB"]) == K]
            ax[i][0].plot(xs, paper, color=col, ls=ls, marker=mk, label=f"eps={eps}, dB={K}%")
            ys = []
            for Rv in xs:
                v, T = get("dpbrem", atk, K, eps, R=Rv)
                ys.append(v)
                if v is not None:
                    Ts.add(T)
                    rows.append(["Fig5", f"{atk_name}, eps={eps}, dB={K}%", f"R0={Rv}", paper[xs.index(Rv)], round(v, 4)])
            pts = [(x, y) for x, y in zip(xs, ys) if y is not None]
            if pts:
                ax[i][1].plot(*zip(*pts), color=col, ls=ls, marker=mk, label=f"eps={eps}, dB={K}%")
            if len(pts) == 4:
                best[(atk, eps, K)] = (xs[int(np.argmax(paper))], pts[int(np.argmax([y for _, y in pts]))][0])
        ax[i][0].set_ylabel(f"{atk_name}\naccuracy")
    for j, t in enumerate(["Paper (read off Figure 5)", f"Ours (T={','.join(map(str, sorted(Ts))) or '?'})"]):
        ax[0][j].set_title(t)
    for j in range(2):
        ax[1][j].set_xlabel("record-level clipping R0"); ax[0][j].set_ylim(0, 1.0)
        for i in range(2):
            ax[i][j].set_xticks([3, 5, 10, 15]); ax[i][j].grid(alpha=.3)
    ax[0][0].legend(fontsize=8, loc="lower left")
    fig.suptitle("MNIST, DP-BREM: accuracy vs R0", y=1.0)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig5_paper_vs_ours.png"), dpi=200); plt.close(fig)

    # ---------------- Table 4 (paper: FEMNIST eps=4; ours: MNIST eps=3) ----------------
    p4 = rd("table4.csv")
    Cs = [0.5, 1, 2, 3, 4]
    lines = ["| setting | " + " | ".join(f"C={c:g}" for c in Cs) + " | best C (ours) | best C (paper, FEMNIST) |", "|" + "---|" * (len(Cs) + 3)]
    for atk, dB in [("no_attack", 0), ("ipm", 10), ("ipm", 20), ("mtb", 10), ("mtb", 20)]:
        vals = []
        for C in Cs:
            v, T = get("dpbrem", atk, dB, 3, C=C)
            vals.append(v)
            if v is not None:
                Ts.add(T)
        pap = [float(r["acc"]) for r in p4 if r["attack"] == atk and int(r["dB"]) == dB]
        got = [v for v in vals if v is not None]
        bo = Cs[int(np.argmax([-1 if v is None else v for v in vals]))] if got else "-"
        label = "no attack" if atk == "no_attack" else f"{atk.upper()} {dB}%"
        lines.append(f"| {label} | " + " | ".join("-" if v is None else f"{v:.3f}" for v in vals) + f" | {bo if len(got) == len(Cs) else '-'} | {Cs[int(np.argmax(pap))]} |")
        for C, v, pv in zip(Cs, vals, pap):
            if v is not None:
                rows.append(["Table4", f"{label}", f"C={C:g}", pv, round(v, 4)])
    open(os.path.join(OUT, "table4_ours_vs_paper.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")

    # ---------------- slide-ready markdown tables (Fig 3, Fig 5) ----------------
    md = ["## Figure 3 (MNIST, eps=3): paper -> ours", "", "| attack | method | 0% | 10% | 20% | 30% |", "|---|---|---|---|---|---|"]
    for atk, atk_name in ATTACKS:
        for key, name, *_ in METHODS:
            cells = []
            for dB in (0, 10, 20, 30):
                pv = [float(r["acc"]) for r in p3 if r["attack"] == atk and r["method"] == key and int(r["dB"]) == dB][0]
                ov = ours3.get((atk, key, dB))
                cells.append(f"{pv:.2f} -> " + ("-" if ov is None else f"**{ov:.3f}**"))
            md.append(f"| {atk_name} | {name} | " + " | ".join(cells) + " |")
    md += ["", "## Figure 5 (MNIST, DP-BREM): paper -> ours", "", "| attack | eps | dB | R0=3 | R0=5 | R0=10 | R0=15 |", "|---|---|---|---|---|---|---|"]
    for atk, atk_name in ATTACKS:
        for eps in (3, 1):
            for K in (20, 30):
                cells = []
                for Rv in (3, 5, 10, 15):
                    pv = [float(r["acc"]) for r in p5 if r["attack"] == atk and int(r["eps"]) == eps and int(r["dB"]) == K and int(r["R0"]) == Rv][0]
                    ov, _ = get("dpbrem", atk, K, eps, R=Rv)
                    cells.append(f"{pv:.2f} -> " + ("-" if ov is None else f"**{ov:.3f}**"))
                md.append(f"| {atk_name} | {eps} | {K}% | " + " | ".join(cells) + " |")
    open(os.path.join(OUT, "fig3_fig5_tables.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")

    # ---------------- comparison CSV + printed summary ----------------
    with open(os.path.join(OUT, "compare.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["figure", "setting", "x", "paper", "ours", "diff", "verdict"])
        for fgr, s, x, pv, ov in rows:
            d = round(ov - float(pv), 4)
            tag = "table4 (different dataset: compare trend only)" if fgr == "Table4" else ("consistent" if abs(d) <= TOL else "needs explanation")
            w.writerow([fgr, s, x, pv, ov, d, tag])
    n = sum(1 for r in rows if r[0] != "Table4")
    ok = sum(1 for r in rows if r[0] != "Table4" and abs(r[4] - float(r[3])) <= TOL)
    print(f"T in results: {sorted(Ts)}")
    print(f"Fig3+Fig5 points found: {n}; within +-{TOL} of the paper: {ok}")
    print(f"Fig3 ranking (DP-BREM > DP-FedSGD > DP-LFH etc.) same as paper at {rank_ok}/{rank_n} (attack, dB) cells with all 3 methods")
    for k, (pb, ob) in best.items():
        print(f"Fig5 best R0 (attack={k[0]}, eps={k[1]}, dB={k[2]}%): paper {pb}, ours {ob}")
    print(f"wrote: {OUT}: fig3_paper_vs_ours.png, fig5_paper_vs_ours.png, fig3_fig5_tables.md, table4_ours_vs_paper.md, compare.csv")


if __name__ == "__main__":
    main()
