"""Figures for Section 3.6 (limitations of iteration 1).

Run from thesis/latex/:  python3 figures/make_figures.py
Writes figures/trained_steps.pdf and figures/task_outcomes.pdf.

Data sources
- trained_steps: iteration 1 selected 32 steps per update (10 "final", 22 memory or
  context; run_agemem_training.py at commit 9ba4f7c4, logged as "Selected 32/... steps
  for training (cap=32; final=10, memory=22, other=0)"). The Terminate share of the
  final steps (72%) is estimated from the iteration 1 base-model evaluation rollouts
  with the same selection rule (latest Stage 3 step of each of 8 rollouts first).
  Iteration 2: 768 steps over 16 updates (Section 4.4): 493 solve, 133 plan,
  78 memory, 64 exploration.
- task_outcomes: correct rollouts (of 8) per training task in iteration 1, rebuilt
  from the per-rollout "Rollout N eval: exec_acc=..." lines of the training logs
  (269 tasks; 59 with 0/8, 47 with 8/8, 1,100 correct rollouts; matches Section 4.2).
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 10,
    "pdf.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#8a8985",
    "axes.labelcolor": "#0b0b0b",
    "xtick.color": "#52514e",
    "ytick.color": "#52514e",
})
INK, INK2, SURFACE, GRID = "#0b0b0b", "#52514e", "#ffffff", "#e6e5e0"

# Categorical slots in fixed order (reference palette, light mode)
C = {
    "Solving (Stage 3)": "#2a78d6",
    "Planning (Stage 2)": "#eb6834",
    "Exploration": "#1baf7a",
    "Memory and context": "#008300",
    "Final: Terminate (est.)": "#eda100",
    "Final: other": "#e87ba4",
}


def trained_steps():
    rows = {
        "Iteration 2": [("Solving (Stage 3)", 493 / 16), ("Planning (Stage 2)", 133 / 16),
                        ("Exploration", 64 / 16), ("Memory and context", 78 / 16)],
        "Iteration 1": [("Memory and context", 22), ("Final: Terminate (est.)", 7.2),
                        ("Final: other", 2.8)],
    }
    fig, ax = plt.subplots(figsize=(6.3, 2.3))
    for y, (name, segs) in enumerate(rows.items()):
        left = 0.0
        for cat, w in segs:
            ax.barh(y, w, left=left, height=0.55, color=C[cat], edgecolor=SURFACE, linewidth=1.5)
            if w >= 4:  # direct label inside wide segments (relief for low-contrast hues)
                dark = C[cat] in ("#2a78d6", "#008300")  # white text on the darker hues
                ax.text(left + w / 2, y, f"{w:.0f}", ha="center", va="center", fontsize=9,
                        color="white" if dark else INK)
            left += w
        ax.text(left + 0.6, y, f"{left:.0f} steps", va="center", fontsize=9, color=INK2)
    ax.set_yticks(range(len(rows)), list(rows))
    ax.set_xlim(0, 56)
    ax.set_xlabel("Trained steps per update (mean)")
    ax.xaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in C.values()]
    ax.legend(handles, list(C), ncol=3, fontsize=8, frameon=False, loc="upper center",
              bbox_to_anchor=(0.45, -0.32))
    fig.tight_layout()
    fig.savefig("figures/trained_steps.pdf", bbox_inches="tight")
    plt.close(fig)


def task_outcomes():
    hist = {0: 59, 1: 26, 2: 16, 3: 15, 4: 13, 5: 21, 6: 40, 7: 32, 8: 47}
    assert sum(hist.values()) == 269 and sum(k * v for k, v in hist.items()) == 1100
    used, skipped = "#2a78d6", "#a3a29c"
    fig, ax = plt.subplots(figsize=(6.3, 2.8))
    xs = list(hist)
    ax.bar(xs, [hist[x] for x in xs], width=0.8,
           color=[skipped if x in (0, 8) else used for x in xs], edgecolor=SURFACE, linewidth=1.5)
    for x in (0, 8):
        ax.text(x, hist[x] + 1.2, f"{hist[x]}\nskipped", ha="center", va="bottom", fontsize=9,
                color=INK)
    ax.text(4, 52, "163 tasks with mixed outcomes\n(used for training)", ha="center",
            va="center", fontsize=9, color=INK)
    ax.set_xticks(xs)
    ax.set_xlabel("Correct rollouts out of 8")
    ax.set_ylabel("Training tasks")
    ax.set_ylim(0, 72)
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig("figures/task_outcomes.pdf", bbox_inches="tight")
    plt.close(fig)




def training_curve():
    """KL from the base model per update and the adapter-verification difference, iteration 1.

    Data: figures/iter1_kl_verification.json, extracted only from the 15 logs of the
    iteration 1 training run (29 Oct - 4 Nov 2026, listed under "logs"): the chain that starts
    fresh in agemem_training_20261029_013608 and ends in agemem_training_20261104_122742
    (adapter step 268), each log resuming the previous adapter. It holds every
    "GRPO update: ... kl=" line (162 updates, in training order) and every
    "Adapter verification: ... diff=" line (176: one after each update and one when each run
    resumed the adapter). The five 28 October test runs (3- and 5-task runs, some with
    beta=0.1 and std-normalised advantages) are excluded.
    """
    import json
    import statistics
    d = json.load(open("figures/iter1_kl_verification.json"))
    kl_t = [t for t, _ in d["kl"]]
    kl = [v for _, v in d["kl"]]
    ver = list(d["ver"])
    x = list(range(1, len(kl) + 1))
    w = 15
    med = [statistics.median(kl[max(0, i - w // 2): i + w // 2 + 1]) for i in range(len(kl))]
    # place each verification at the number of updates completed before it
    vx = [sum(1 for t in kl_t if t <= tv) for tv, _ in ver]
    vy = [v for _, v in ver]

    fig, ax = plt.subplots(figsize=(6.3, 3.0))
    ax.plot(x, kl, color="#2a78d6", linewidth=0.8, alpha=0.35)
    ax.plot(x, med, color="#2a78d6", linewidth=2.0,
            label="KL from base model per update (nats/token; line: running median of 15)")
    ax.scatter(vx, vy, s=14, color="#eb6834", edgecolor=SURFACE, linewidth=0.6, zorder=3,
               label="Adapter verification difference (nats, 5-token probe)")
    ax.set_yscale("log")
    top = 1.0  # a few unstable updates reach far higher; drawn as markers on the top edge
    over = [(xi, v) for xi, v in zip(x, kl) if v > top]
    ax.scatter([xi for xi, _ in over], [top] * len(over), marker="^", s=22, color="#2a78d6",
               zorder=3, label=f"Update with KL above 1 ({len(over)}; values not to scale)")
    ax.set_ylim(1e-4, top * 1.4)
    ax.set_xlim(0, len(kl) + 2)
    ax.set_xlabel("GRPO update (in training order)")
    ax.set_ylabel("nats (log scale)")
    ax.yaxis.grid(True, color=GRID, linewidth=0.6, which="major")
    ax.set_axisbelow(True)
    ax.legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1)
    fig.tight_layout()
    fig.savefig("figures/training_curve.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    trained_steps()
    task_outcomes()
    training_curve()
