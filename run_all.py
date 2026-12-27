"""Run every experiment in the paper (45 runs). Finished runs are skipped.

Usage: python run_all.py --index index.csv [any other train.py option]
"""
import argparse
import subprocess
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a, extra = ap.parse_known_args()
    train = str(Path(__file__).with_name("train.py"))

    jobs = []
    for seed in a.seeds:
        # Task ablation on all planes.
        for task in ("seg", "cls", "joint"):
            jobs.append(["--task", task, "--seed", seed])
        # Leave-one-plane-out and its size-matched reference.
        for plane in ("ax", "co", "sa"):
            for aug in ("basic", "strong"):
                for mode in ("--holdout", "--match"):
                    jobs.append([mode, plane, "--aug", aug, "--seed", seed])

    for i, job in enumerate(jobs, 1):
        print(f"=== run {i}/{len(jobs)} ===", flush=True)
        subprocess.run([sys.executable, train, *map(str, job), *extra], check=True)


if __name__ == "__main__":
    main()
