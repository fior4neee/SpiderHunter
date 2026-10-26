#!/usr/bin/env python3
"""Split spider2-lite.jsonl into train/test sets, stratified by task type.

--split_by task (default): shuffle individual tasks; a database can appear in both splits.
--split_by db: every task of a database goes to the same split, so test databases are
unseen during training (no schema leakage through weights or the AgeMem memory store).
"""
import json
import random
import argparse
from collections import Counter, defaultdict


def task_prefix(task):
    return task["instance_id"].rstrip("0123456789")


def split_by_task(tasks, train_ratio):
    # Group by type prefix (bq, ga, local, sf, sf_bq)
    groups = defaultdict(list)
    for t in tasks:
        groups[task_prefix(t)].append(t)

    train, test = [], []
    for prefix, group_tasks in sorted(groups.items()):
        random.shuffle(group_tasks)
        split = int(len(group_tasks) * train_ratio)
        train.extend(group_tasks[:split])
        test.extend(group_tasks[split:])
        print(f"  {prefix}: {split} train / {len(group_tasks) - split} test")
    return train, test


def split_by_db(tasks, train_ratio):
    by_db = defaultdict(list)
    for t in tasks:
        by_db[t["db"]].append(t)

    # Stratify databases by the majority prefix of their tasks (e.g. ga4 has 16 ga + 1 bq -> ga)
    strata = defaultdict(list)
    for db, db_tasks in by_db.items():
        majority = Counter(task_prefix(t) for t in db_tasks).most_common(1)[0][0]
        strata[majority].append(db)

    train, test = [], []
    for prefix, dbs in sorted(strata.items()):
        dbs.sort()
        random.shuffle(dbs)
        target = len([t for db in dbs for t in by_db[db]]) * train_ratio
        n_train, train_dbs, test_dbs = 0, [], []
        # Greedily add a database to train only if it moves the task count closer to target
        for db in dbs:
            size = len(by_db[db])
            if abs(n_train + size - target) < abs(n_train - target):
                train_dbs.append(db)
                n_train += size
            else:
                test_dbs.append(db)
        n_test = sum(len(by_db[db]) for db in test_dbs)
        train.extend(t for db in train_dbs for t in by_db[db])
        test.extend(t for db in test_dbs for t in by_db[db])
        print(f"  {prefix}: {n_train} train / {n_test} test tasks "
              f"({len(train_dbs)} / {len(test_dbs)} dbs)")

    assert not ({t["db"] for t in train} & {t["db"] for t in test})
    return train, test


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, default="../../spider2-lite/spider2-lite.jsonl")
    parser.add_argument("--train_ratio", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=str, default="./examples")
    parser.add_argument("--split_by", choices=["task", "db"], default="task",
                        help="'db' keeps each database entirely in train or test")
    args = parser.parse_args()

    random.seed(args.seed)

    with open(args.input) as f:
        tasks = [json.loads(line) for line in f if line.strip()]

    if args.split_by == "db":
        train, test = split_by_db(tasks, args.train_ratio)
    else:
        train, test = split_by_task(tasks, args.train_ratio)

    random.shuffle(train)
    random.shuffle(test)

    suffix = "-bydb" if args.split_by == "db" else ""
    train_path = f"{args.output_dir}/spider2-lite-train{suffix}.jsonl"
    test_path = f"{args.output_dir}/spider2-lite-test{suffix}.jsonl"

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
