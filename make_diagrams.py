"""Conceptual figures: TMCBF architecture (Fig. 1) and protocol schematic (Fig. 2)."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "figures")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "savefig.dpi": 300})


def box(ax, x, y, w, h, title, body, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.015", fc=fc, ec="#2c3e50", lw=0.8))
    ax.text(x + w / 2, y + h - 0.035, title, ha="center", va="top", fontsize=7.5, fontweight="bold")
    ax.text(x + w / 2, y + h - 0.085, body, ha="center", va="top", fontsize=6.3, linespacing=1.25)


def arrow(ax, a, b):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=9, lw=0.8, color="#2c3e50"))


def architecture():
    fig, ax = plt.subplots(figsize=(7.0, 3.6)); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    w, h = 0.215, 0.36
    top = [("M1 Setup", "pinned environment\nconfig manifest\nseeds, audit log", "#eaf2f8"),
           ("M2 Ingestion & metadata", "timestamp validation\nSHA dedup, label conflicts\nperiod assignment", "#eaf2f8"),
           ("M3 Feature engineering", "static feature groups\ntrain-only imputation,\nscaling (in pipeline)", "#eaf2f8"),
           ("M4 Model catalogue", "baseline, linear, tree\nensembles, MLP\nunified fit / score API", "#eaf2f8")]
    bot = [("M5 Temporal protocols", "Fixed-Anchor\nExpanding, Sliding(W)\nC1–C3, π-calibrated metrics", "#fdedec"),
           ("M6 Drift analysis", "PSI, KS, Wasserstein\ndomain-classifier AUC\nIW correction vs. oracle", "#fef5e7"),
           ("M7 Explanation & statistics", "SHAP profiles, AD (JSD)\nKendall τ, top-k overlap\nFriedman–Nemenyi, Wilcoxon–Holm", "#e9f7ef"),
           ("M8 Reporting", "AUT, β_decay, CIs\ntables, figures\nsplit manifests, logs", "#f4ecf7")]
    xs = [0.015 + i * 0.247 for i in range(4)]
    for x, (t, b, c) in zip(xs, top):
        box(ax, x, 0.58, w, h, t, b, c)
    for x, (t, b, c) in zip(xs, bot):
        box(ax, x, 0.07, w, h, t, b, c)
    for i in range(3):
        arrow(ax, (xs[i] + w, 0.76), (xs[i + 1], 0.76)); arrow(ax, (xs[i] + w, 0.25), (xs[i + 1], 0.25))
    arrow(ax, (xs[3] + w / 2, 0.58), (xs[0] + w / 2, 0.43 + 0.0))
    ax.text(0.5, 0.505, "timestamped static features  →  chronological splits", ha="center", fontsize=6.5, style="italic", color="#555")
    fig.savefig(os.path.join(FIG, "fig_architecture.png"), bbox_inches="tight"); plt.close(fig)


def protocols():
    fig, axs = plt.subplots(3, 1, figsize=(7.0, 2.6), sharex=True)
    K, A = 12, 4
    names = ["Fixed-Anchor", "Expanding", "Sliding (W = 2)"]
    for ax, name in zip(axs, names):
        ax.set_xlim(-2.6, K + 0.2); ax.set_ylim(0, 3.2); ax.axis("off")
        ax.text(-2.5, 1.6, name, va="center", fontsize=8, fontweight="bold")
        for r, k in enumerate([5, 7, 9]):
            y = 2.3 - r * 0.95
            for p in range(K):
                if name == "Fixed-Anchor":
                    tr = p < A
                elif name == "Expanding":
                    tr = p < k
                else:
                    tr = k - 2 <= p < k
                fc = "#2471a3" if tr else ("#c0392b" if p == k else "#f2f3f4")
                ax.add_patch(Rectangle((p + 0.05, y), 0.9, 0.7, fc=fc, ec="#bbb", lw=0.4))
    for p in range(K):
        axs[-1].text(p + 0.5, -0.35, f"P{p + 1}", ha="center", fontsize=6)
    axs[0].add_patch(Rectangle((0.02, 0.15), A - 0.02, 3.0, fill=False, ec="#2471a3", lw=1.0, ls="--"))
    axs[0].text(A / 2, 3.25, "anchor block", ha="center", fontsize=6.5, color="#2471a3")
    h1 = Rectangle((0, 0), 1, 1, fc="#2471a3"); h2 = Rectangle((0, 0), 1, 1, fc="#c0392b"); h3 = Rectangle((0, 0), 1, 1, fc="#f2f3f4", ec="#bbb")
    fig.legend([h1, h2, h3], ["training periods", "test period P_k", "unused"], loc="lower center", ncol=3, frameon=False, fontsize=7,
               bbox_to_anchor=(0.55, -0.04))
    fig.savefig(os.path.join(FIG, "fig_protocols.png"), bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    architecture(); protocols()
