#!/usr/bin/env python3
"""
Manual clean-up of rollout working folders. Never called by the training loop.

Each rollout folder (<task>_r<k>) starts as a copy of examples/<task>/ — database
folders, .sqlite files and the BigQuery / Snowflake credential file. This script
removes ONLY those copied inputs. Everything the agent created itself (Python
scripts, notes, result.csv, ...) is kept. The originals in examples/ are untouched.

Dry run (default) — shows what would be removed:
    python3 clean_rollout_inputs.py agemem_training_results/<run_folder>
    python3 clean_rollout_inputs.py agemem_training_results            # every run

Actually delete:
    python3 clean_rollout_inputs.py agemem_training_results/<run_folder> --delete

Limit to some tasks:
    python3 clean_rollout_inputs.py <run_folder> --task bq024 --task local064 --delete
"""

import argparse
import os
import re
import shutil
import sys

ROLLOUT_RE = re.compile(r"^(?P<task>.+)_r\d+$")


def size_of(path: str) -> int:
    if os.path.islink(path) or os.path.isfile(path):
        return os.path.getsize(path) if os.path.exists(path) else 0
    total = 0
    for root, _, files in os.walk(path):
        for name in files:
            fp = os.path.join(root, name)
            if not os.path.islink(fp):
                total += os.path.getsize(fp)
    return total


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{int(n)} B"
        n /= 1024


def find_rollout_dirs(root: str):
    """Rollout folders directly inside ``root`` or one level below it."""
    found = []
    for base in [root] + [os.path.join(root, d) for d in sorted(os.listdir(root))]:
        if not os.path.isdir(base):
            continue
        for name in sorted(os.listdir(base)):
            path = os.path.join(base, name)
            if os.path.isdir(path) and ROLLOUT_RE.match(name):
                found.append(path)
    return sorted(set(found))


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description="Remove copied task inputs from rollout folders (manual use only).")
    ap.add_argument("path", help="A run folder, or the folder containing run folders")
    ap.add_argument("--examples", default=os.path.join(here, "examples"),
                    help="Folder holding the original task inputs (default: ./examples)")
    ap.add_argument("--task", action="append", default=[], help="Only clean this task id (repeatable)")
    ap.add_argument("--delete", action="store_true", help="Actually delete. Without this, nothing is removed.")
    args = ap.parse_args()

    if not os.path.isdir(args.path):
        sys.exit(f"Not a folder: {args.path}")
    if not os.path.isdir(args.examples):
        sys.exit(f"Examples folder not found: {args.examples}")

    total = 0
    removed = 0
    skipped_unknown = []
    for rollout in find_rollout_dirs(args.path):
        task = ROLLOUT_RE.match(os.path.basename(rollout)).group("task")
        if args.task and task not in args.task:
            continue
        source = os.path.join(args.examples, task)
        if not os.path.isdir(source):
            skipped_unknown.append(rollout)
            continue
        # Only names that exist in examples/<task>/ count as copied inputs
        input_names = set(os.listdir(source))
        for name in sorted(os.listdir(rollout)):
            if name not in input_names:
                continue
            target = os.path.join(rollout, name)
            size = size_of(target)
            total += size
            print(f"{'delete' if args.delete else 'would delete'}  {human(size):>10}  {target}")
            if args.delete:
                if os.path.isdir(target) and not os.path.islink(target):
                    shutil.rmtree(target)
                else:
                    os.remove(target)
                removed += 1

    for rollout in skipped_unknown:
        print(f"skipped (no examples/<task> to compare against): {rollout}")
    verb = "Freed" if args.delete else "Would free"
    print(f"\n{verb} {human(total)}" + (f" ({removed} items removed)" if args.delete else "  — re-run with --delete to remove"))


if __name__ == "__main__":
    main()
