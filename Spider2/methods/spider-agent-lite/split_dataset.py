#!/usr/bin/env python3
"""Split spider2-lite.jsonl into train/test sets, stratified by task type."""
import json
import random
import argparse
from collections import defaultdict

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, default="../../spider2-lite/spider2-lite.jsonl")
    parser.add_argument("--train_ratio", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=str, default="./examples")
    args = parser.parse_args()

    random.seed(args.seed)

    with open(args.input) as f:
        tasks = [json.loads(line) for line in f if line.strip()]

    # Group by type prefix (bq, ga, local, sf, sf_bq)
    groups = defaultdict(list)
    for t in tasks:
        tid = t["instance_id"]
        prefix = tid.rstrip("0123456789")
        groups[prefix].append(t)

    train, test = [], []
    for prefix, group_tasks in sorted(groups.items()):
        random.shuffle(group_tasks)
        split = int(len(group_tasks) * args.train_ratio)
        train.extend(group_tasks[:split])
        test.extend(group_tasks[split:])
        print(f"  {prefix}: {split} train / {len(group_tasks) - split} test")

    random.shuffle(train)
    random.shuffle(test)

    train_path = f"{args.output_dir}/spider2-lite-train.jsonl"
    test_path = f"{args.output_dir}/spider2-lite-test.jsonl"

    with open(train_path, "w") as f:
        for t in train:
            f.write(json.dumps(t) + "\n")

    with open(test_path, "w") as f:
        for t in test:
            f.write(json.dumps(t) + "\n")

    print(f"\nTotal: {len(train)} train / {len(test)} test")
    print(f"Saved to:\n  {train_path}\n  {test_path}")


if __name__ == "__main__":
    main()
