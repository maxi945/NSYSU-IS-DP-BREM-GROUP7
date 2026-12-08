"""Summarize completed MNIST Figure 3 runs and compare with PDF plot estimates."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from read_result import summarize

methods = {
    "DP-BREM": ([104.869995, 107.923996, 121.300995], "#0072b2"),
    "DP-LFH": ([107.088013, 171.436005, 170.461014], "#a0522d"),
    "DP-FedSGD": ([105.288025, 114.378021, 137.422028], "#e97918"),
}
ratios = (0, 20, 30)
results = {}
for path in sorted(Path("results/fig3").glob("*.p")):
    row, _, _ = summarize(str(path))
    method, ratio = row["method"], row["K"]
    if (method in methods and ratio in ratios and row["T"] == 1000
            and row["seed"] == 1 and row["n"] == 100 and row["dataset"] == "mnist"
            and row["attack"] == ("ipm" if ratio else "no_attack")
            and row["sigma"] == 0.06 and row["C"] == 1):
        results[method, ratio] = row

def estimate(y):
    # Linear y axis: 100% at 101.872 and 0% at 179.243 PDF points.
    return 100 * (179.243 - y) / (179.243 - 101.872)

out = Path("results/fig3")
out.mkdir(parents=True, exist_ok=True)
fig, ax = plt.subplots(figsize=(7.6, 4.6), layout="constrained")
fields = ["method", "malicious_pct", "paper_estimate_pct", "group_pct",
          "group_minus_paper_pp", "group_drop_from_0_pp", "source"]
with (out / "comparison.csv").open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    for method, (paper_y, color) in methods.items():
        paper = [estimate(y) for y in paper_y]
        baseline = results.get((method, 0))
        observed_x, observed_y = [], []
        for ratio, expected in zip(ratios, paper):
            row = results.get((method, ratio))
            observed = row["final_acc"] * 100 if row else None
            writer.writerow(dict(zip(fields, [
                method, ratio, round(expected, 1),
                round(observed, 2) if row else "",
                round(observed - expected, 2) if row else "",
                round(baseline["final_acc"] * 100 - observed, 2) if row and baseline else "",
                row["file"] if row else "",
            ])))
            if row:
                observed_x.append(ratio)
                observed_y.append(observed)
        ax.plot(ratios, paper, "--", color=color, alpha=0.65, label=f"{method} (paper estimate)")
        if observed_x:
            ax.plot(observed_x, observed_y, "o-", color=color, label=f"{method} (Group 7)")
ax.set(title=f"Group 7 | MNIST Figure 3, IPM ({len(results)}/9 runs)",
       xlabel="Malicious clients (%)", ylabel="Test accuracy (%)", xticks=ratios, ylim=(0, 102))
ax.grid(axis="y", alpha=0.2)
ax.legend(ncol=2, fontsize=8, loc="lower left")
fig.savefig(out / "comparison.png", dpi=180)
print(f"Completed formal runs: {len(results)}/9")

