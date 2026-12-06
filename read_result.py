"""
(group7) Read the result files (.p) written by main.py.

Each .p file holds [args, result], where result = {"t_list", "test_loss", "test_acc"}:
50 evaluation points t = linspace(1, T-1, 50) on the full MNIST test set (10,000 images).
The paper's final accuracy (Sec. 6) is the mean accuracy over iterations 0.9T..T,
computed here as the mean of the evaluation points with t >= 0.9T.

Usage:
    python read_result.py results/fig3/dpbrem_noattack_eps3_seed1.p            # summary + curve
    python read_result.py results/fig3/*.p --no-curve                           # one line per file
    python read_result.py results/fig3/*.p --no-curve --csv results/fig3.csv    # also write a CSV
"""
import argparse
import csv
import pickle

import numpy as np


def method_name(a):
    """Map the code's options to the method names used in the paper."""
    if a.aggregate_method == "average" and a.client_clip_type == "center_clip" and a.client_momentum > 0:
        if a.privacy_type == "cdp":
            return "DP-BREM"
        if a.privacy_type == "ldp":
            return "DP-LFH"
        if a.privacy_type == "no_dp":
            return "LFH(no-DP)"
    if a.aggregate_method == "average" and a.client_clip_type == "direct_clip" and a.client_momentum == 0 and a.privacy_type == "cdp":
        return "DP-FedSGD"
    if a.aggregate_method == "median" and a.privacy_type == "cdp":
        return "DP-CM"
    return "custom"


def summarize(path):
    a, res = pickle.load(open(path, "rb"))
    t = np.asarray(res["t_list"]).astype(int)  # multi-run (-r k) results store t_list as float
    acc = np.asarray(res["test_acc"])
    last = t >= 0.9 * a.num_iters
    if not last.any():  # very short runs (T < 10): use the last evaluation point
        last[-1] = True
    row = {
        "file": path,
        "method": method_name(a),
        "dataset": a.name_dataset,
        "privacy_type": a.privacy_type,
        "sigma": a.noise_multiplier,
        "R": a.max_record_grad_norm,
        "C": a.max_client_clip_norm,
        "beta": a.client_momentum,
        "attack": a.attack_type,
        "K": a.num_bad_clients,
        "n": a.num_clients,
        "T": a.num_iters,
        "runs": a.num_runs,
        "seed": getattr(a, "seed", None),
        "final_acc": round(float(acc[last].mean()), 4),
        "last_acc": round(float(acc[-1]), 4),
    }
    return row, t, acc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs="+")
    parser.add_argument("--csv", default=None, help="write one summary row per file to this CSV")
    parser.add_argument("--no-curve", action="store_true", help="do not print the accuracy curve")
    opt = parser.parse_args()

    rows = []
    for path in opt.files:
        row, t, acc = summarize(path)
        rows.append(row)
        print(f"{row['file']}")
        print(f"  method={row['method']}  privacy={row['privacy_type']}  sigma={row['sigma']}  R={row['R']}  C={row['C']}  beta={row['beta']}"
              f"  attack={row['attack']}  K={row['K']}/{row['n']}  T={row['T']}  runs={row['runs']}  seed={row['seed']}")
        print(f"  final_acc (mean over t >= 0.9T) = {row['final_acc']:.4f}   last_acc (t={t[-1]}) = {row['last_acc']:.4f}")
        if not opt.no_curve:
            print("  t      test_acc")
            for ti, ai in zip(t, acc):
                print(f"  {ti:<6d} {ai:.4f}")

    if opt.csv:
        with open(opt.csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"wrote {opt.csv}")


if __name__ == "__main__":
    main()
