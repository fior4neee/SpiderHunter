"""Score run.py (plain Spider Agent) output with the same grader AgeMem uses.

Each run.py process with a different --suffix is one rollout, so four processes
(suffixes r0..r3) give pass@1 and pass@4 comparable to an AgeMem run with K=4.

    python3.11 eval_spider_agent.py \
        --output_dir /data/eval_results/spider_agent_bydb \
        --runs qwen-27b-r0,qwen-27b-r1,qwen-27b-r2,qwen-27b-r3 \
        --compare base=/data/eval_results/base_bydb \
        --compare step268=/data/eval_results/adapter_step268
"""
import argparse
import glob
import json
import logging
import os

from run_agemem_training import evaluate_rollout

DIFFS = ["easy", "medium", "hard"]


def load_agemem(folder):
    """instance_id -> number of correct rollouts, from an AgeMem results folder (any depth)."""
    out = {}
    for f in glob.glob(os.path.join(folder, "**", "*_agemem_grpo.json"), recursive=True):
        with open(f) as fh:
            d = json.load(fh)
        ev = d.get("eval_results") or []
        out[d["instance_id"]] = sum(1 for e in ev if e.get("success"))
    return out


def summary(rows, label):
    """rows: list of (difficulty, correct, n). Prints pass@1 / pass@n overall and by difficulty."""
    parts = []
    for name in ["ALL"] + DIFFS:
        sel = [r for r in rows if name == "ALL" or r[0] == name]
        if not sel:
            continue
        p1 = 100 * sum(c / n for _, c, n in sel) / len(sel)
        pk = 100 * sum(c > 0 for _, c, _ in sel) / len(sel)
        parts.append(f"{name} n={len(sel)} pass@1={p1:.1f}% pass@k={pk:.1f}%")
    print(f"{label}: " + " | ".join(parts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output_dir", required=True, help="run.py --output_dir")
    ap.add_argument("--runs", required=True, help="Comma-separated experiment ids (model name + '-' + suffix)")
    ap.add_argument("--dataset_path", default="./examples/spider2-lite-test-bydb.jsonl")
    ap.add_argument("--gold_dir", default="../../spider2-lite/evaluation_suite/gold")
    ap.add_argument("--no_sf", action="store_true", default=True)
    ap.add_argument("--compare", action="append", default=[],
                    help="name=AgeMem results folder, for a task-by-task comparison (repeatable)")
    ap.add_argument("--save", default=None, help="Write per-task scores to this JSON file")
    args = ap.parse_args()
    logging.basicConfig(level=logging.ERROR)

    with open(args.dataset_path) as f:
        tasks = [json.loads(l) for l in f if l.strip()]
    if args.no_sf:
        tasks = [t for t in tasks if "sf" not in t["instance_id"]]
    runs = args.runs.split(",")
    gold_dir = os.path.abspath(args.gold_dir)

    scores, diff, missing = {}, {}, 0
    for t in tasks:
        iid = t["instance_id"]
        diff[iid] = t.get("difficulty", "?")
        results = []
        for r in runs:
            mnt = os.path.join(args.output_dir, r, iid)
            if not os.path.exists(os.path.join(mnt, "spider", "result.json")):
                results = None
                break
            results.append(bool(evaluate_rollout(iid, mnt, gold_dir)["success"]))
        if results is None:
            missing += 1
            continue
        scores[iid] = results

    print(f"Tasks finished in all {len(runs)} runs: {len(scores)}/{len(tasks)} ({missing} not finished yet)")
    rows = [(diff[i], sum(v), len(v)) for i, v in scores.items()]
    summary(rows, f"Spider Agent (k={len(runs)})")
    dist = {}
    for _, c, _ in rows:
        dist[c] = dist.get(c, 0) + 1
    print("  tasks by correct count:", dict(sorted(dist.items())))

    for spec in args.compare:
        name, folder = spec.split("=", 1)
        other = load_agemem(folder)
        common = [i for i in scores if i in other]
        if not common:
            print(f"\nvs {name}: no tasks in common")
            continue
        print(f"\nvs {name} on the same {len(common)} tasks")
        summary([(diff[i], sum(scores[i]), len(scores[i])) for i in common], "  Spider Agent")
        summary([(diff[i], other[i], 4) for i in common], f"  {name}")
        sa = {i: sum(scores[i]) / len(scores[i]) for i in common}
        ag = {i: other[i] / 4 for i in common}
        print(f"  per task: {name} better {sum(ag[i] > sa[i] for i in common)}, "
              f"Spider Agent better {sum(sa[i] > ag[i] for i in common)}, "
              f"tie {sum(ag[i] == sa[i] for i in common)}")
        print(f"  solved only by {name}: {[i for i in common if other[i] > 0 and not any(scores[i])]}")
        print(f"  solved only by Spider Agent: {[i for i in common if any(scores[i]) and other[i] == 0]}")

    if args.save:
        with open(args.save, "w") as f:
            json.dump({i: {"difficulty": diff[i], "correct": v} for i, v in scores.items()}, f, indent=2)


if __name__ == "__main__":
    main()
