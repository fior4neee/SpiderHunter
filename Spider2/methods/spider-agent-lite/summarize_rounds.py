#!/usr/bin/env python3
"""Summarise a --rounds run: pass rate per task and round, the update after each task,
and the first round against the last.

    python3 summarize_rounds.py /data/agemem_training_results/<run folder>

The first round's rollouts come from the starting adapter; the last round's (the
evaluation round with --eval_round) come from the adapter after all training rounds.
"""
import argparse
import glob
import json
import math
import os
import re
import statistics


def load_round(folder):
    out = {}
    for f in glob.glob(os.path.join(folder, "*_agemem_grpo.json")):
        with open(f, encoding="utf-8") as fh:
            d = json.load(fh)
        evals = [e for e in d.get("eval_results") or [] if e is not None]
        tau3 = []
        for g in d.get("group_trajectories") or []:
            t3 = (g or {}).get("tau_3") or {}
            tau3.append(len(t3.get("trajectory", []) if isinstance(t3, dict) else t3))
        out[d["instance_id"]] = {
            "ok": sum(1 for e in evals if e.get("success") or float(e.get("exec_acc", 0)) >= 1.0),
            "n": len(evals),
            "train": d.get("train_result") or {},
            "skip": d.get("train_skip_reason"),
            "model": (d.get("model_used") or "").split("/", 1)[-1],
            "stage3": statistics.mean(tau3) if tau3 else 0.0,
        }
    return out


def two_proportion_z(k1, n1, k2, n2):
    if n1 == 0 or n2 == 0:
        return float("nan"), float("nan")
    p = (k1 + k2) / (n1 + n2)
    se = math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2)) if 0 < p < 1 else 0.0
    if se == 0:
        return 0.0, 1.0
    z = (k2 / n2 - k1 / n1) / se
    return z, math.erfc(abs(z) / math.sqrt(2))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    args = ap.parse_args()

    rounds = sorted((int(m.group(1)), p) for p in glob.glob(os.path.join(args.run_dir, "round*"))
                    if (m := re.search(r"round(\d+)$", p)) and os.path.isdir(p))
    if not rounds:
        raise SystemExit(f"No round folders in {args.run_dir}")
    data = {r: load_round(p) for r, p in rounds}
    tasks = sorted({t for d in data.values() for t in d})

    print("Correct rollouts per task and round")
    print(f"{'task':<12}" + "".join(f"{'round ' + str(r):>10}" for r, _ in rounds))
    for t in tasks:
        cells = [f"{data[r][t]['ok']}/{data[r][t]['n']}" if t in data[r] else "-" for r, _ in rounds]
        print(f"{t:<12}" + "".join(f"{c:>10}" for c in cells))
    totals = []
    for r, _ in rounds:
        k = sum(v["ok"] for v in data[r].values())
        n = sum(v["n"] for v in data[r].values())
        totals.append((r, k, n))
    print(f"{'total':<12}" + "".join(f"{f'{k}/{n}':>10}" for _, k, n in totals))
    print(f"{'rate %':<12}" + "".join(f"{(100 * k / n if n else 0):>10.1f}" for _, k, n in totals))
    print(f"{'stage 3':<12}" + "".join(
        f"{statistics.mean(v['stage3'] for v in data[r].values()):>10.1f}" if data[r] else f"{'-':>10}"
        for r, _ in rounds))

    print("\nUpdates (KL from base / clipped share of tokens / steps trained / steps lost to memory)")
    for r, _ in rounds:
        for t in tasks:
            v = data[r].get(t)
            if not v:
                continue
            tr = v["train"]
            if tr and not tr.get("error"):
                print(f"  round {r} {t:<12} KL {tr.get('mean_kl', 0):.4f}  clip {tr.get('clip_frac', 0):.4f}  "
                      f"steps {tr.get('steps_processed', 0)}  lost {tr.get('steps_skipped_oom', 0)}  "
                      f"-> {v['model']}")
            else:
                reason = tr.get("error") if tr else v["skip"]
                print(f"  round {r} {t:<12} not trained ({reason})")

    (r1, k1, n1), (rl, kl, nl) = totals[0], totals[-1]
    if rl != r1:
        z, pval = two_proportion_z(k1, n1, kl, nl)
        common = [t for t in tasks if t in data[r1] and t in data[rl]]
        diffs = [data[rl][t]["ok"] / data[rl][t]["n"] - data[r1][t]["ok"] / data[r1][t]["n"]
                 for t in common if data[r1][t]["n"] and data[rl][t]["n"]]
        up = sum(d > 0 for d in diffs)
        down = sum(d < 0 for d in diffs)
        print(f"\nRound {r1} -> round {rl}: {k1}/{n1} ({100 * k1 / n1:.1f}%) -> {kl}/{nl} "
              f"({100 * kl / nl:.1f}%), change {100 * (kl / nl - k1 / n1):+.1f} points")
        print(f"  tasks up {up}, down {down}, unchanged {len(diffs) - up - down}")
        print(f"  two-proportion z = {z:.2f}, p = {pval:.3f} (rollouts treated as independent, "
              f"so this overstates the evidence)")


if __name__ == "__main__":
    main()
