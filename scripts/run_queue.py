"""
(group7) Run a list of main.py jobs, N at a time, and skip the ones that are already finished.

Jobs file: one job per line = the main.py arguments, which must include --filename results/<folder>/<name>.p .
Empty lines and lines starting with # are ignored. The log of each job goes to logs/<folder>_<name>.log
(the naming of README section 5). A job whose .p file already exists is skipped, so the queue can be
restarted after an interruption. Jobs start in file order.

Usage (repo root, venv active):
    python scripts/run_queue.py scripts/jobs_member1_1223.txt -j 3
    python scripts/run_queue.py scripts/jobs_member1_1223.txt --dry-run      # only list what would run
"""
import argparse
import os
import shlex
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def parse_jobs(path):
    jobs = []
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        argv = shlex.split(line)
        out = argv[argv.index("--filename") + 1]
        folder = os.path.basename(os.path.dirname(out))
        name = os.path.splitext(os.path.basename(out))[0]
        jobs.append((argv, out, os.path.join("logs", f"{folder}_{name}.log")))
    return jobs


def stamp():
    return time.strftime("%m-%d %H:%M:%S")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs")
    ap.add_argument("-j", "--parallel", type=int, default=3)
    ap.add_argument("--dry-run", action="store_true")
    opt = ap.parse_args()
    os.chdir(REPO)

    jobs = parse_jobs(opt.jobs)
    todo = [j for j in jobs if not os.path.exists(j[1])]
    print(f"{stamp()} {len(jobs)} jobs, {len(jobs) - len(todo)} already done, {len(todo)} to run, {opt.parallel} at a time",
          flush=True)
    if opt.dry_run:
        for argv, out, log in todo:
            print("  " + out)
        return

    os.makedirs("logs", exist_ok=True)
    running, failed, done = [], [], 0
    while todo or running:
        while todo and len(running) < opt.parallel:
            argv, out, log = todo.pop(0)
            fh = open(log, "w")
            proc = subprocess.Popen([sys.executable, "-u", "main.py"] + argv, stdout=fh, stderr=subprocess.STDOUT)
            running.append((proc, fh, out, log, time.time()))
            print(f"{stamp()} start  {out}", flush=True)
        time.sleep(5)
        for item in running[:]:
            proc, fh, out, log, t0 = item
            if proc.poll() is None:
                continue
            fh.close()
            running.remove(item)
            mins = (time.time() - t0) / 60
            final = ""
            for line in open(log, errors="replace"):
                if line.startswith("final_acc"):
                    final = line.strip().split("=")[-1].strip()
            if proc.returncode == 0 and os.path.exists(out):
                done += 1
                print(f"{stamp()} done   {out}  final_acc={final}  ({mins:.1f} min)", flush=True)
            else:
                failed.append(out)
                print(f"{stamp()} FAILED {out}  exit={proc.returncode}  see {log}", flush=True)
    print(f"{stamp()} queue finished: {done} done, {len(failed)} failed", flush=True)
    for out in failed:
        print(f"  failed: {out}", flush=True)


if __name__ == "__main__":
    main()
