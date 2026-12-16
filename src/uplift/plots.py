"""Static figures for the README (light surface only)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

TEXT = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"
NEUTRAL = "#8c8c8c"
# categorical slots, fixed order
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]

plt.rcParams.update(
    {
        "font.size": 10,
        "text.color": TEXT,
        "axes.labelcolor": MUTED,
        "axes.edgecolor": GRID,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "figure.dpi": 150,
        "savefig.bbox": "tight",
        "savefig.facecolor": "white",
    }
)


def _save(fig, path: Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def effects(rows: list[dict], path: Path) -> None:
    """Average treatment effects with 95% CIs, one panel per outcome."""
    panels = [
        ("visit", "Visit rate (pp)", 100),
        ("conversion", "Conversion rate (pp)", 100),
        ("spend", "Spend per customer ($)", 1),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(11, 2.4), sharey=True)
    for ax, (outcome, title, scale) in zip(axes, panels):
        sub = [r for r in rows if r["outcome"] == outcome]
        for i, r in enumerate(sub):
            est, lo, hi = r["estimate"] * scale, r["ci_low"] * scale, r["ci_high"] * scale
            ax.plot([lo, hi], [i, i], color=SERIES[0], linewidth=2, solid_capstyle="round")
            ax.plot(est, i, "o", color=SERIES[0], markersize=8, markeredgecolor="white", markeredgewidth=2)
            ax.annotate(f"{est:+.2f}", (est, i), xytext=(0, 9), textcoords="offset points", ha="center", color=TEXT)
        ax.axvline(0, color=NEUTRAL, linewidth=1)
        ax.set_yticks(range(len(sub)), [r["arm_label"] for r in sub])
        ax.set_ylim(len(sub) - 0.5, -0.6)
        ax.set_xlim(left=min(0, ax.get_xlim()[0]) - 0.02 * abs(ax.get_xlim()[1]))
        ax.grid(axis="y", visible=False)
        ax.set_title(title)
    fig.suptitle("Effect of each e-mail vs no e-mail (difference in means, 95% CI)", x=0.01, ha="left", fontsize=11, color=MUTED)
    fig.tight_layout()
    _save(fig, path)


def qini(curves: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]], path: Path) -> None:
    """Qini curves on the hold-out set; one panel per arm."""
    fig, axes = plt.subplots(1, len(curves), figsize=(11, 4), sharey=True)
    for ax, (arm_label, models) in zip(np.atleast_1d(axes), curves.items()):
        end = None
        learners = {k: v for k, v in models.items() if not k.startswith("Rule")}
        for color, (name, (frac, q)) in zip(SERIES, learners.items()):
            ax.plot(frac * 100, q * 100, color=color, linewidth=2, label=name)
            end = q[-1] * 100
        for name, (frac, q) in models.items():
            if name.startswith("Rule"):
                ax.plot(frac * 100, q * 100, color=TEXT, linewidth=1.5, linestyle=":", marker="o", markersize=5, label=name)
        ax.plot([0, 100], [0, end], color=NEUTRAL, linewidth=1.5, linestyle="--", label="Random targeting")
        ax.set_title(arm_label)
        ax.set_xlabel("Customers e-mailed, ranked by predicted uplift (%)")
        ax.set_xlim(0, 100)
    np.atleast_1d(axes)[0].set_ylabel("Incremental visits per 100 treated customers")
    handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout()
    _save(fig, path)


def uplift_bins(tables: dict[str, dict], path: Path) -> None:
    """Observed uplift per bin of predicted uplift; one panel per arm."""
    fig, axes = plt.subplots(1, len(tables), figsize=(11, 3.4), sharey=True)
    for ax, (arm_label, item) in zip(np.atleast_1d(axes), tables.items()):
        table = item["table"]
        x = np.arange(len(table))
        obs, err = table["observed_uplift"] * 100, 1.96 * table["se"] * 100
        ax.bar(x, obs, width=0.6, color=SERIES[0])
        ax.errorbar(x, obs, yerr=err, fmt="none", ecolor=TEXT, elinewidth=1.2, capsize=3)
        ax.axhline(item["ate"] * 100, color=NEUTRAL, linewidth=1.5, linestyle="--")
        ax.axhline(0, color=NEUTRAL, linewidth=1)
        labels = [f"{i}" for i in table["bin"]]
        labels[0] += "\n(highest predicted)"
        labels[-1] += "\n(lowest predicted)"
        ax.set_xticks(x, labels)
        ax.grid(axis="x", visible=False)
        ax.set_title(f"{arm_label}: {item['model']}")
        ax.set_xlabel("Fifth of hold-out customers by predicted uplift (dashed line: average effect)")
    np.atleast_1d(axes)[0].set_ylabel("Observed uplift in visit rate (pp)")
    fig.tight_layout()
    _save(fig, path)
