"""
(group7) Table 3 of the paper: running time (ms) per round per client on MNIST.

Four settings x three batch sizes (record sampling rate p = 0.05 / 0.1 / 0.2, i.e. ~30 / 60 / 120 records):
    Baseline (FedSGD)          --privacy-type no_dp -beta 0 -C -1
    FedSGD+DP (efficient)      --privacy-type cdp -sigma 0.06 -R 10 -beta 0 -C -1
    DP-BREM (DP+robust)        the Figure 3 DP-BREM setting (cdp, center_clip, -C 1, -beta 0.9, sigma 0.06, R 10)
    FedSGD+DP (inefficient)    FedSGD+DP with --use-inefficient-clip

Each run trains --rounds rounds (default 30) without evaluation, drops the first --warmup rounds (default 5),
and takes mean round time / number of clients (n = 100). The three fast settings are run --repeats times in
turn (default 3) and the median is reported, because a laptop's speed drifts by several % (heat); the
inefficient setting is run once. The algorithm is not changed: this script only
replaces train.test_model by a no-op and wraps train.tqdm to timestamp every round (after cuda synchronize).
Run it alone on the machine: other jobs running at the same time distort the timings.

Usage (repo root):
    python scripts/bench_table3.py                      # writes results/table3/table3.csv and .json
    python scripts/bench_table3.py --rounds 8 --warmup 2 --out results/smoke/table3_test   # quick test
"""
import argparse
import csv
import json
import os
import platform
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import torch  # noqa: E402

import args as args_mod  # noqa: E402
import train  # noqa: E402

SETTINGS = [
    ("Baseline (FedSGD)", "--privacy-type no_dp -beta 0 -C -1"),
    ("FedSGD+DP (efficient)", "--privacy-type cdp -sigma 0.06 -R 10 -beta 0 -C -1"),
    ("DP-BREM (DP+robust)", "--privacy-type cdp -sigma 0.06 -R 10 --client-clip-type center_clip -C 1 -beta 0.9"),
    ("FedSGD+DP (inefficient)", "--privacy-type cdp -sigma 0.06 -R 10 -beta 0 -C -1 --use-inefficient-clip"),
]
BATCH = [(30, 0.05), (60, 0.1), (120, 0.2)]
PAPER_MS = {  # Table 3 of the paper, NVIDIA Tesla P100
    30: [11.80, 13.31, 13.72, 41.06],
    60: [18.23, 19.79, 20.27, 76.70],
    120: [31.22, 33.18, 33.70, 149.32],
}

_stamps = []


def _timed_tqdm(iterable, **kwargs):
    for x in iterable:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        _stamps.append(time.perf_counter())
        yield x
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    _stamps.append(time.perf_counter())


def time_one(extra, p, rounds, warmup, seed):
    sys.argv = ["main.py", "-D", "mnist", "--aggregate-method", "average", "--attack-type", "no_attack",
                "-T", str(rounds), "-p", str(p), "--seed", str(seed)] + extra.split()
    a = args_mod.get_args()
    args_mod.check_args(a, print_args=False)
    _stamps.clear()
    train.train_one_run(a)
    d = [_stamps[i + 1] - _stamps[i] for i in range(len(_stamps) - 1)][warmup:]
    sec_per_round = sum(d) / len(d)
    return sec_per_round, 1000 * sec_per_round / a.num_clients


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--repeats", type=int, default=3, help="runs per setting; the median is reported")
    ap.add_argument("--repeats-inefficient", type=int, default=1, help="runs of the (slow) inefficient setting")
    ap.add_argument("--out", default=os.path.join("results", "table3", "table3"), help="output path without extension")
    opt = ap.parse_args()

    os.chdir(REPO)
    train.tqdm = _timed_tqdm
    train.test_model = lambda *a, **k: (0.0, 0.0)

    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"device: {gpu}  torch {torch.__version__}  rounds={opt.rounds} warmup={opt.warmup}", flush=True)
    rows = []
    for batch, p in BATCH:  # the settings take turns for one batch size, so they see the same machine state
        samples = {name: [] for name, _ in SETTINGS}
        for rep in range(opt.repeats):
            for name, extra in SETTINGS:
                if "--use-inefficient-clip" in extra and rep >= opt.repeats_inefficient:
                    continue  # 5-15x slower than the others: its overhead is not sensitive to a few % of noise
                spr, mspc = time_one(extra, p, opt.rounds, opt.warmup, opt.seed)
                samples[name].append((mspc, spr))
                print(f"batch {batch:3d} (p={p})  rep {rep + 1}  {name:24s} {mspc:8.2f} ms/client/round", flush=True)
        ms = []
        for (name, extra), paper in zip(SETTINGS, PAPER_MS[batch]):
            vals = sorted(samples[name])
            mspc, spr = vals[len(vals) // 2]  # median (upper median for an even count)
            ms.append(mspc)
            rows.append({"batch": batch, "p": p, "setting": name, "ms_per_client_round": round(mspc, 2),
                         "sec_per_round": round(spr, 4), "repeats": len(vals),
                         "all_ms": " ".join(f"{v[0]:.2f}" for v in samples[name]), "paper_ms": paper})
        base = ms[0]
        for r, m, paper in zip(rows[-4:], ms, PAPER_MS[batch]):
            r["overhead_vs_baseline_pct"] = round(100 * (m / base - 1), 1)
            r["paper_overhead_pct"] = round(100 * (paper / PAPER_MS[batch][0] - 1), 1)

    os.makedirs(os.path.dirname(opt.out) or ".", exist_ok=True)
    with open(opt.out + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    meta = {"device": gpu, "torch": torch.__version__, "python": platform.python_version(),
            "rounds": opt.rounds, "warmup": opt.warmup, "seed": opt.seed, "repeats": opt.repeats,
            "repeats_inefficient": opt.repeats_inefficient, "rows": rows}
    with open(opt.out + ".json", "w") as f:
        json.dump(meta, f, indent=1)

    print("\nms per round per client (overhead vs Baseline; paper in brackets)")
    print(f"{'batch':>5s}  " + "  ".join(f"{n:>26s}" for n, _ in SETTINGS))
    for batch, _ in BATCH:
        rr = [r for r in rows if r["batch"] == batch]
        print(f"{batch:5d}  " + "  ".join(
            f"{r['ms_per_client_round']:7.2f} ({r['overhead_vs_baseline_pct']:+5.1f}% [{r['paper_overhead_pct']:+5.1f}%])"
            for r in rr))
    print(f"wrote {opt.out}.csv / .json")


if __name__ == "__main__":
    main()
