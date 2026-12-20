"""
(group7) Run list for the 12/23 report. One command runs a whole set of experiments and skips finished ones.
Finished = a .p file with exactly the same parameters exists anywhere under results/ (any file name).

    python scripts/jobs.py --dry-run              # person 2 default: fig3 + fig5_eps3, only prints what is missing
    python scripts/jobs.py --parallel 3           # run the missing ones, 3 at a time
    python scripts/jobs.py --set table4 --parallel 3        # person 1: Table 4 (C), MNIST version
    python scripts/jobs.py --set fig5_eps1 --parallel 3     # person 1: Figure 5, eps=1 part

Sets (MNIST, n=100, q=1, p=0.05, lr 0.1 -> 0.01, seed 1):
    fig3       DP-BREM / DP-LFH / DP-FedSGD x {IPM, MTB} x K in {10,20,30} + no-attack, eps=3 (sigma=0.06), R0=10, C=1
    fig5_eps3  DP-BREM x {IPM, MTB} x K in {20,30} x R0 in {3,5,10,15}, eps=3  (R0=10 is the same run as fig3)
    fig5_eps1  same with eps=1 (sigma=0.15)
    table4     DP-BREM, C in {0.5,1,2,3,4} x {no attack, IPM K10/K20, MTB K10/K20}, eps=3
"""
import argparse, os, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import SIGMA, METHODS, make_key, index_results, cli_args

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def job(out, fig, method, attack, K, eps, R=10, C=1, T=1000):
    name = f"{method}_{'noattack' if attack == 'no_attack' else f'{attack}_K{K}'}"
    if fig == "fig5":
        name += f"_R{R:g}"
    if fig == "table4":
        name += f"_C{C:g}"
    name += f"_eps{eps}_seed1"
    path = os.path.join(out, fig, name + ".p").replace("\\", "/")
    sigma = SIGMA[eps]
    return {"name": name, "fig": fig, "path": path, "key": make_key(method, attack, K, sigma, R, C, T),
            "args": cli_args(method, attack, K, sigma, R, C, T, path)}


def build(sets, out, T):
    jobs = []
    for s in sets:
        if s == "fig3":
            for atk in ("mtb", "ipm"):                      # slow MTB K=30 first
                for K in (30, 20, 10):
                    for m in METHODS:
                        jobs.append(job(out, "fig3", m, atk, K, 3, T=T))
            for m in METHODS:
                jobs.append(job(out, "fig3", m, "no_attack", 0, 3, T=T))
        elif s in ("fig5_eps3", "fig5_eps1"):
            eps = 3 if s.endswith("3") else 1
            for atk in ("ipm", "mtb"):                      # IPM first: if time runs out, MTB is the part to drop
                for K in (30, 20):
                    for R in (3, 5, 10, 15):
                        jobs.append(job(out, "fig5", "dpbrem", atk, K, eps, R=R, T=T))
        elif s == "table4":
            for C in (0.5, 1, 2, 3, 4):
                jobs.append(job(out, "table4", "dpbrem", "no_attack", 0, 3, C=C, T=T))
                for atk in ("ipm", "mtb"):
                    for K in (10, 20):
                        jobs.append(job(out, "table4", "dpbrem", atk, K, 3, C=C, T=T))
        else:
            raise SystemExit(f"unknown set {s}")
    seen, uniq = set(), []               # the same run can appear in two sets (e.g. fig3 and fig5 R0=10)
    for j in jobs:
        if j["key"] not in seen:
            seen.add(j["key"]); uniq.append(j)
    return uniq


def running_cmdlines():
    """command lines of python processes now running (Windows), or None if this can't be checked"""
    if os.name != "nt":
        return None
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command",
                              "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | ForEach-Object { $_.CommandLine }"],
                             capture_output=True, text=True, timeout=60).stdout
        return out.replace("\\", "/")
    except Exception:
        return None


def fmt(sec):
    sec = int(sec); return f"{sec // 3600}h{sec % 3600 // 60:02d}m"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", nargs="+", default=["fig3", "fig5_eps3"])
    ap.add_argument("--parallel", type=int, default=1)
    ap.add_argument("--T", type=int, default=1000, help="1000 for the real runs; e.g. 10 for a smoke test")
    ap.add_argument("--out", default="results", help="results root (default: results)")
    ap.add_argument("--only", nargs="+", default=None, help="keep only runs whose name contains one of these strings")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    jobs = build(a.set, a.out, a.T)
    if a.only:
        jobs = [j for j in jobs if any(o in j["name"] for o in a.only)]
    idx = index_results(os.path.join(ROOT, a.out))
    done = [j for j in jobs if j["key"] in idx]
    todo = [j for j in jobs if j["key"] not in idx]
    print(f"{len(jobs)} runs in {a.set}; {len(done)} already done; {len(todo)} to run (T={a.T}, parallel={a.parallel})")
    for j in done:
        print(f"  done already: {j['name']:<34} <- {os.path.relpath(idx[j['key']], ROOT)}")
    if a.dry_run:
        for j in todo:
            print(f"  to run: python main.py {' '.join(j['args'])}")
        return
    if not todo:
        print("nothing to run"); return

    log_dir = os.path.join(ROOT, "logs")
    os.makedirs(log_dir, exist_ok=True)
    for j in todo:
        os.makedirs(os.path.join(ROOT, os.path.dirname(j["path"])), exist_ok=True)
    running, queue, failed, finished = [], [], [], 0
    procs = running_cmdlines()
    for j in todo:   # still running from an earlier window? wait for it, don't start it twice
        lp = os.path.join(log_dir, f"{j['fig']}_{j['name']}.log")
        alive = (j["path"] in procs) if procs is not None else (os.path.exists(lp) and time.time() - os.path.getmtime(lp) < 180)
        if alive and os.path.exists(lp):
            running.append((j, None, lp))
            print(f"  still running from before, will wait for it: {j['name']}")
        else:
            queue.append(j)
    env = dict(os.environ)
    if a.parallel > 1:  # several processes: one CPU thread each (otherwise they fight and get much slower)
        env.setdefault("OMP_NUM_THREADS", "1"); env.setdefault("MKL_NUM_THREADS", "1")
    env["PYTHONUNBUFFERED"] = "1"
    t0 = time.time()
    while queue or running:
        while queue and len(running) < a.parallel:
            j = queue.pop(0)
            lf = open(os.path.join(log_dir, f"{j['fig']}_{j['name']}.log"), "w", encoding="utf-8")
            p = subprocess.Popen([sys.executable, "main.py"] + j["args"], cwd=ROOT, stdout=lf, stderr=subprocess.STDOUT, env=env)
            running.append((j, p, lf))
            print(f"[{fmt(time.time() - t0)}] start  {j['name']}", flush=True)
        time.sleep(10)
        for item in running[:]:
            j, p, lf = item
            if p is None:   # started by an earlier window: finished when its .p appears, lost if its log stops for 15 min
                exists = os.path.exists(os.path.join(ROOT, j["path"]))
                if not exists and time.time() - os.path.getmtime(lf) < 900:
                    continue
                running.remove(item); ok = exists
            elif p.poll() is not None:
                lf.close(); running.remove(item)
                ok = p.returncode == 0 and os.path.exists(os.path.join(ROOT, j["path"]))
            else:
                continue
            if True:
                finished += 1
                el = time.time() - t0
                left = len(todo) - finished
                eta = f", about {fmt(el / finished * left)} left" if left else ""
                print(f"[{fmt(el)}] {'done  ' if ok else 'FAILED'} {j['name']}   ({finished}/{len(todo)}{eta})", flush=True)
                if not ok:
                    failed.append(j["name"])
    if failed:
        print(f"FAILED: {failed}  (see logs/; run the same command again to retry only these)")
        sys.exit(1)
    print("all finished")


if __name__ == "__main__":
    main()
