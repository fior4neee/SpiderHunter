#!/usr/bin/env python3
"""Generate dataset statistics charts from a spider2 JSONL file.

Usage:
    python3 gen_dataset_stats.py <input.jsonl> [--out-dir <dir>]

Outputs PNG charts into <out-dir> (defaults to same directory as input).
Designed to work with spider2-lite.jsonl, spider2-snow.jsonl, spider2-dbt.jsonl.
"""

import argparse
import json
import os
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import base64

COLORS = {
    "blue": "#3b82f6",
    "indigo": "#6366f1",
    "violet": "#8b5cf6",
    "amber": "#f59e0b",
    "emerald": "#10b981",
    "rose": "#f43f5e",
    "slate": "#64748b",
    "cyan": "#06b6d4",
    "pink": "#ec4899",
    "lime": "#84cc16",
    "orange": "#f97316",
    "teal": "#14b8a6",
    "sky": "#0ea5e9",
    "fuchsia": "#d946ef",
    "red": "#ef4444",
    "yellow": "#eab308",
    "green": "#22c55e",
    "purple": "#a855f7",
    "gray": "#9ca3af",
}
PALETTE = list(COLORS.values())


def load_data(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def get_question(item):
    return item.get("question") or item.get("instruction") or ""


def get_db(item):
    return item.get("db") or item.get("db_id") or "unknown"


def classify_ek_temporal(item):
    ek = item.get("external_knowledge")
    has_ek = ek is not None and str(ek).strip().lower() not in ("", "null", "none")
    temporal = str(item.get("temporal", "")).strip().lower()
    has_temporal = temporal in ("yes", "true", "1")
    if has_ek and has_temporal:
        return "Both"
    elif has_ek:
        return "External Knowledge Only"
    elif has_temporal:
        return "Temporal Only"
    else:
        return "Neither"


def stratify_length(qlen):
    if qlen < 150:
        return "Short (<150)"
    elif qlen < 300:
        return "Medium (150-299)"
    elif qlen < 500:
        return "Long (300-499)"
    else:
        return "Very Long (500+)"


LENGTH_ORDER = ["Short (<150)", "Medium (150-299)", "Long (300-499)", "Very Long (500+)"]
EK_ORDER = ["Neither", "External Knowledge Only", "Temporal Only", "Both"]
DIFFICULTY_ORDER = ["Easy (<80)", "Medium (80-159)", "Hard (160+)", "Unknown"]
DIFFICULTY_COLORS = {"Easy (<80)": "#22c55e", "Medium (80-159)": "#f59e0b", "Hard (160+)": "#ef4444", "Unknown": "#9ca3af"}


def classify_difficulty(toks):
    if toks is None:
        return "Unknown"
    if toks < 80:
        return "Easy (<80)"
    elif toks < 160:
        return "Medium (80-159)"
    else:
        return "Hard (160+)"


def load_eval_metadata(jsonl_path):
    """Load extra fields (temporal, toks) from the eval JSONL that aren't in the main dataset file."""
    base = Path(jsonl_path).parent
    stem = Path(jsonl_path).stem
    eval_candidates = [
        base / "evaluation_suite" / "gold" / f"{stem.replace('-', '')}_eval.jsonl",
        base / "evaluation_suite" / "gold" / f"{stem}_eval.jsonl",
    ]
    meta = {}
    for eval_path in eval_candidates:
        if eval_path.exists():
            with open(eval_path) as f:
                for line in f:
                    if not line.strip():
                        continue
                    entry = json.loads(line)
                    iid = entry.get("instance_id")
                    if iid:
                        meta[iid] = entry
            if meta:
                break
    return meta


def enrich_data(data, jsonl_path):
    """Merge eval metadata (e.g. temporal) into task items that are missing those fields."""
    meta = load_eval_metadata(jsonl_path)
    for item in data:
        iid = item.get("instance_id")
        if iid and iid in meta:
            for key in ("temporal",):
                if key not in item and key in meta[iid]:
                    item[key] = meta[iid][key]
    return data


def load_token_counts(jsonl_path):
    """Load SQL token counts for difficulty classification.

    Tries multiple sources:
    1. 'toks' field in the dataset's eval JSONL
    2. Gold SQL files in the dataset's evaluation_suite/gold/sql/
    3. For snow: mapped lite eval toks via sf_ prefix stripping
    4. For snow: lite gold SQL files
    """
    base = Path(jsonl_path).parent
    stem = Path(jsonl_path).stem
    toks_map = {}

    # Detect if this is a snow dataset
    is_snow = "snow" in stem.lower()

    # Try eval JSONL in evaluation_suite
    eval_candidates = [
        base / "evaluation_suite" / "gold" / f"{stem.replace('-', '')}_eval.jsonl",
        base / "evaluation_suite" / "gold" / f"{stem}_eval.jsonl",
    ]
    for eval_path in eval_candidates:
        if eval_path.exists():
            with open(eval_path) as f:
                for line in f:
                    if not line.strip():
                        continue
                    entry = json.loads(line)
                    if "toks" in entry:
                        toks_map[entry["instance_id"]] = int(entry["toks"])
            if toks_map:
                break

    # Try gold SQL directory
    sql_dir = base / "evaluation_suite" / "gold" / "sql"
    if sql_dir.is_dir():
        for sql_file in sql_dir.glob("*.sql"):
            iid = sql_file.stem
            if iid not in toks_map:
                toks_map[iid] = len(sql_file.read_text().split())

    # For snow datasets: also pull from lite sources
    if is_snow:
        lite_base = base.parent / "spider2-lite"
        lite_eval_path = lite_base / "evaluation_suite" / "gold" / "spider2lite_eval.jsonl"
        lite_toks = {}
        if lite_eval_path.exists():
            with open(lite_eval_path) as f:
                for line in f:
                    if not line.strip():
                        continue
                    entry = json.loads(line)
                    if "toks" in entry:
                        lite_toks[entry["instance_id"]] = int(entry["toks"])

        lite_sql_dir = lite_base / "evaluation_suite" / "gold" / "sql"

        # Map snow IDs to lite via sf_ prefix
        data = load_data(jsonl_path)
        for item in data:
            sid = item["instance_id"]
            if sid in toks_map:
                continue
            lite_id = sid.replace("sf_", "")
            if lite_id in lite_toks:
                toks_map[sid] = lite_toks[lite_id]
            elif lite_sql_dir.is_dir():
                lite_sql = lite_sql_dir / f"{lite_id}.sql"
                if lite_sql.exists():
                    toks_map[sid] = len(lite_sql.read_text().split())

    return toks_map


def fig_to_base64(fig):
    from io import BytesIO
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor="white")
    buf.seek(0)
    b64 = base64.b64encode(buf.read()).decode("utf-8")
    plt.close(fig)
    return b64


def chart_ek_temporal(data, dataset_name):
    cats = [classify_ek_temporal(d) for d in data]
    counts = Counter(cats)
    ordered = [c for c in EK_ORDER if counts.get(c, 0) > 0]
    vals = [counts[c] for c in ordered]
    colors = [PALETTE[i] for i in range(len(ordered))]

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(ordered, vals, color=colors, edgecolor="white", linewidth=0.5)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                str(v), ha="center", va="bottom", fontsize=11, fontweight="bold")
    ax.set_ylabel("Number of Tasks", fontsize=12)
    ax.set_title(f"{dataset_name} — External Knowledge & Temporal", fontsize=14, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_ylim(0, max(vals) * 1.15)
    fig.tight_layout()
    return fig


def chart_question_length(data, dataset_name):
    cats = [classify_ek_temporal(d) for d in data]
    lengths = [len(get_question(d)) for d in data]
    strats = [stratify_length(l) for l in lengths]

    ek_by_strat = {}
    for s, c in zip(strats, cats):
        ek_by_strat.setdefault(s, Counter())[c] += 1

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left: histogram of question lengths
    ax = axes[0]
    ax.hist(lengths, bins=30, color=PALETTE[0], edgecolor="white", linewidth=0.5, alpha=0.85)
    ax.set_xlabel("Question Length (chars)", fontsize=11)
    ax.set_ylabel("Count", fontsize=11)
    ax.set_title("Question Length Distribution", fontsize=13, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.axvline(x=150, color=PALETTE[3], linestyle="--", alpha=0.6, linewidth=1)
    ax.axvline(x=300, color=PALETTE[3], linestyle="--", alpha=0.6, linewidth=1)
    ax.axvline(x=500, color=PALETTE[3], linestyle="--", alpha=0.6, linewidth=1)
    for xv, label in [(150, "150"), (300, "300"), (500, "500")]:
        ax.text(xv + 5, ax.get_ylim()[1] * 0.9, label, fontsize=9, color=PALETTE[3], alpha=0.8)

    # Right: stacked bar of EK/temporal by length bucket
    ax = axes[1]
    present_ek = [c for c in EK_ORDER if any(ek_by_strat.get(s, {}).get(c, 0) > 0 for s in LENGTH_ORDER)]
    ek_colors = {c: PALETTE[i] for i, c in enumerate(EK_ORDER)}
    bottoms = [0] * len(LENGTH_ORDER)
    for ek_cat in present_ek:
        vals = [ek_by_strat.get(s, {}).get(ek_cat, 0) for s in LENGTH_ORDER]
        ax.bar(LENGTH_ORDER, vals, bottom=bottoms, color=ek_colors[ek_cat],
               label=ek_cat, edgecolor="white", linewidth=0.5)
        bottoms = [b + v for b, v in zip(bottoms, vals)]
    for i, total in enumerate(bottoms):
        ax.text(i, total + 0.5, str(total), ha="center", fontsize=10, fontweight="bold")
    ax.set_ylabel("Count", fontsize=11)
    ax.set_title("Length Buckets × EK/Temporal", fontsize=13, fontweight="bold")
    ax.legend(fontsize=9, loc="upper right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="x", labelsize=9)

    fig.suptitle(f"{dataset_name} — Question Length Analysis", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    return fig


def chart_db_distribution(data, dataset_name):
    dbs = Counter(get_db(d) for d in data)
    top_n = 25
    most_common = dbs.most_common(top_n)
    if len(dbs) > top_n:
        rest = sum(c for _, c in dbs.most_common()[top_n:])
        most_common.append(("(other)", rest))

    labels = [x[0] for x in most_common]
    vals = [x[1] for x in most_common]
    colors = [PALETTE[i % len(PALETTE)] for i in range(len(labels))]

    fig, ax = plt.subplots(figsize=(10, max(6, len(labels) * 0.28)))
    bars = ax.barh(list(reversed(labels)), list(reversed(vals)),
                   color=list(reversed(colors)), edgecolor="white", linewidth=0.5)
    for bar, v in zip(bars, reversed(vals)):
        ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2,
                str(v), va="center", fontsize=9, fontweight="bold")
    ax.set_xlabel("Number of Tasks", fontsize=11)
    ax.set_title(f"{dataset_name} — Tasks by Database (top {top_n})", fontsize=14, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xlim(0, max(vals) * 1.12)
    ax.tick_params(axis="y", labelsize=9)
    fig.tight_layout()
    return fig


def chart_ek_temporal_by_db(data, dataset_name):
    """Horizontal stacked bar: top DBs broken down by EK/temporal category."""
    db_ek = {}
    for d in data:
        db = get_db(d)
        cat = classify_ek_temporal(d)
        db_ek.setdefault(db, Counter())[cat] += 1

    db_totals = {db: sum(c.values()) for db, c in db_ek.items()}
    top_dbs = sorted(db_totals, key=db_totals.get, reverse=True)[:20]

    present_ek = [c for c in EK_ORDER if any(db_ek.get(db, {}).get(c, 0) > 0 for db in top_dbs)]
    ek_colors = {c: PALETTE[i] for i, c in enumerate(EK_ORDER)}

    fig, ax = plt.subplots(figsize=(10, max(5, len(top_dbs) * 0.32)))
    top_dbs_rev = list(reversed(top_dbs))
    lefts = [0] * len(top_dbs_rev)
    for ek_cat in present_ek:
        vals = [db_ek.get(db, {}).get(ek_cat, 0) for db in top_dbs_rev]
        ax.barh(top_dbs_rev, vals, left=lefts, color=ek_colors[ek_cat],
                label=ek_cat, edgecolor="white", linewidth=0.5)
        lefts = [l + v for l, v in zip(lefts, vals)]
    for i, total in enumerate(lefts):
        ax.text(total + 0.3, i, str(total), va="center", fontsize=9, fontweight="bold")
    ax.set_xlabel("Number of Tasks", fontsize=11)
    ax.set_title(f"{dataset_name} — Top 20 DBs × EK/Temporal", fontsize=14, fontweight="bold")
    ax.legend(fontsize=9, loc="lower right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="y", labelsize=9)
    fig.tight_layout()
    return fig


def chart_difficulty(data, toks_map, dataset_name):
    """Bar chart of Easy / Medium / Hard / Unknown difficulty."""
    diffs = [classify_difficulty(toks_map.get(d.get("instance_id"))) for d in data]
    counts = Counter(diffs)
    present = [d for d in DIFFICULTY_ORDER if counts.get(d, 0) > 0]
    vals = [counts[d] for d in present]
    colors = [DIFFICULTY_COLORS[d] for d in present]

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(present, vals, color=colors, edgecolor="white", linewidth=0.5)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                str(v), ha="center", va="bottom", fontsize=11, fontweight="bold")
    ax.set_ylabel("Number of Tasks", fontsize=12)
    ax.set_title(f"{dataset_name} — SQL Difficulty (by gold SQL token count)", fontsize=14, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_ylim(0, max(vals) * 1.15)
    fig.tight_layout()
    return fig


def chart_difficulty_by_db(data, toks_map, dataset_name):
    """Horizontal stacked bar: top DBs broken down by difficulty."""
    db_diff = {}
    for d in data:
        db = get_db(d)
        diff = classify_difficulty(toks_map.get(d.get("instance_id")))
        db_diff.setdefault(db, Counter())[diff] += 1

    db_totals = {db: sum(c.values()) for db, c in db_diff.items()}
    top_dbs = sorted(db_totals, key=db_totals.get, reverse=True)[:20]
    present_diff = [d for d in DIFFICULTY_ORDER if any(db_diff.get(db, {}).get(d, 0) > 0 for db in top_dbs)]

    fig, ax = plt.subplots(figsize=(10, max(5, len(top_dbs) * 0.32)))
    top_dbs_rev = list(reversed(top_dbs))
    lefts = [0] * len(top_dbs_rev)
    for diff_cat in present_diff:
        vals = [db_diff.get(db, {}).get(diff_cat, 0) for db in top_dbs_rev]
        ax.barh(top_dbs_rev, vals, left=lefts, color=DIFFICULTY_COLORS[diff_cat],
                label=diff_cat, edgecolor="white", linewidth=0.5)
        lefts = [l + v for l, v in zip(lefts, vals)]
    for i, total in enumerate(lefts):
        ax.text(total + 0.3, i, str(total), va="center", fontsize=9, fontweight="bold")
    ax.set_xlabel("Number of Tasks", fontsize=11)
    ax.set_title(f"{dataset_name} — Top 20 DBs × Difficulty", fontsize=14, fontweight="bold")
    ax.legend(fontsize=9, loc="lower right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="y", labelsize=9)
    fig.tight_layout()
    return fig


def generate_all(jsonl_path, out_dir=None):
    data = load_data(jsonl_path)
    data = enrich_data(data, jsonl_path)
    dataset_name = Path(jsonl_path).stem.replace("-", " ").replace("_", " ").title()

    if out_dir is None:
        out_dir = Path(jsonl_path).parent
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    prefix = Path(jsonl_path).stem
    toks_map = load_token_counts(jsonl_path)
    covered = sum(1 for d in data if d.get("instance_id") in toks_map)
    print(f"  Token counts: {covered}/{len(data)} tasks covered")

    charts = {}

    def save_chart(fig, name, label):
        path = out_dir / f"{prefix}_{name}.png"
        fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
        charts[name] = fig_to_base64(fig)
        print(f"  Saved: {path}")

    save_chart(chart_difficulty(data, toks_map, dataset_name), "difficulty", "Difficulty")
    save_chart(chart_difficulty_by_db(data, toks_map, dataset_name), "difficulty_by_db", "Difficulty by DB")
    save_chart(chart_ek_temporal(data, dataset_name), "ek_temporal", "EK/Temporal")
    save_chart(chart_question_length(data, dataset_name), "question_length", "Question Length")
    save_chart(chart_db_distribution(data, dataset_name), "db_distribution", "DB Distribution")
    save_chart(chart_ek_temporal_by_db(data, dataset_name), "ek_by_db", "EK by DB")

    json_path = out_dir / f"{prefix}_charts.json"
    summary = {
        "dataset": dataset_name,
        "total_tasks": len(data),
        "source_file": str(jsonl_path),
        "charts": charts,
    }
    with open(json_path, "w") as f:
        json.dump(summary, f)
    print(f"  Charts JSON: {json_path}")

    return summary


def embed_into_html(html_path, stats_dict):
    """Replace the EMBEDDED_STATS block inside app.html with actual data."""
    with open(html_path, "r") as f:
        html = f.read()

    marker_start = '// Auto-generated by gen_dataset_stats.py --embed. Do not edit manually.'
    marker_end = '</script>'

    idx_start = html.find(marker_start)
    if idx_start == -1:
        raise RuntimeError(f"Could not find embed marker in {html_path}")
    idx_end = html.find(marker_end, idx_start)
    if idx_end == -1:
        raise RuntimeError(f"Could not find closing </script> after embed marker")

    new_block = marker_start + "\n    var EMBEDDED_STATS = " + json.dumps(stats_dict) + ";\n"
    html = html[:idx_start] + new_block + html[idx_end:]

    with open(html_path, "w") as f:
        f.write(html)
    print(f"  Embedded {len(stats_dict)} dataset(s) into {html_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="+", help="Path(s) to spider2 .jsonl file(s)")
    parser.add_argument("--out-dir", default=None, help="Output directory for PNGs (default: same as input)")
    parser.add_argument("--embed", default=None, help="Path to app.html — embed chart data directly into it")
    args = parser.parse_args()

    all_stats = {}
    for inp in args.input:
        print(f"Generating charts for: {inp}")
        summary = generate_all(inp, args.out_dir)
        key = Path(inp).stem
        all_stats[key] = summary

    if args.embed:
        embed_into_html(args.embed, all_stats)

    print("Done.")
