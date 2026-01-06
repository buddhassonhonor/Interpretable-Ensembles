

"""
Swarm plot of robust accuracy on real datasets (default minimal vs. alternative selections).

Reads exp/real_results_acc80.jsonl produced by run_real_datasets.py and writes
figures/real_robustness_baseline.pdf as swarm plots per dataset with mean markers.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb

HERE = Path(__file__).parent
DATA_PATH = HERE / "real_results_acc80.jsonl"
OUT_PATH = HERE.parent / "figures" / "real_robustness_baseline.pdf"


def load_results(path: Path) -> Dict[str, Dict[str, List[float]]]:
    by_ds = {}
    if not path.exists():
        print(f"Warning: Data file {path} not found.")
        return by_ds

    with path.open() as f:
        for line in f:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            ds = row["dataset"]
            if (
                "robust_acc_min" not in row
                or "robust_acc_best" not in row
                or "robust_acc_stable" not in row
            ):
                continue
            by_ds.setdefault(ds, {"default": [], "baseline": [], "stable": []})
            by_ds[ds]["default"].append(row["robust_acc_min"])
            by_ds[ds]["baseline"].append(row["robust_acc_best"])
            by_ds[ds]["stable"].append(row["robust_acc_stable"])
    return by_ds


def plot_swarm(by_ds: Dict[str, Dict[str, List[float]]]) -> None:
    # Fixed order for readability.
    order = ["Breast Cancer", "Wine (class 0 vs rest)", "Iris (class 0 vs rest)", "Banknote", "Ionosphere", "Sonar"]
    
    # Define colors explicitly so they can be reused in the legend
    # Blue, Orange, Green
    colors = ["#4c72b0", "#dd8452", "#55a868"]
    
    cats = [
        ("default", "Default minimal", colors[0], -0.2),
        ("baseline", "Robust selection", colors[1], 0.0),
        ("stable", "Stability selection", colors[2], 0.2),
    ]
    
    rng = np.random.default_rng(0)

    # Use a wider figure to prevent crowding
    fig, ax = plt.subplots(figsize=(10, 5))
    
    xticks = []
    labels = []
    base = 1.0
    
    all_vals = [] # Collect all values to auto-scale Y axis

    for ds in order:
        if ds not in by_ds:
            continue
            
        for key, _label, color, offset in cats:
            vals = by_ds[ds][key]
            if not vals:
                continue
            
            all_vals.extend(vals)
            
            x_center = base + offset
            
            # 1. Swarm/Jitter plot for raw data points
            # Narrow jitter to strictly separate categories
            jitter = rng.normal(loc=x_center, scale=0.03, size=len(vals))
            
            ax.scatter(
                jitter,
                vals,
                color=color,
                alpha=0.55,
                edgecolor="white",
                linewidth=0.5,
                s=40,
                zorder=3,
            )
            
            # 2. Mean and Error Bar (Diamond marker)
            mean_val = float(np.mean(vals))
            
            if len(vals) > 1:
                std = float(np.std(vals, ddof=1))
                # 95% Confidence Interval approx
                half = 1.96 * std / np.sqrt(len(vals))
            else:
                half = 0.0
            
            ax.errorbar(
                x_center,
                mean_val,
                yerr=half,
                fmt="D",         # Diamond marker
                markersize=6,
                color=color,     # Use the category color
                markeredgecolor="black", # Black border to make it distinct
                markeredgewidth=0.8,
                ecolor="black",  # Black error bar
                elinewidth=1.2,
                capsize=3,
                zorder=5,
            )
            
        xticks.append(base)
        # Add newline to long labels if necessary, or just use raw ds name
        labels.append(ds)
        base += 1.0  # Increment base

    ax.set_xticks(xticks)
    ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=11)
    ax.set_ylabel(r"Robust accuracy at $\rho=0.2$", fontsize=12)
    
    # Auto-scale y with padding
    if all_vals:
        ymin = max(0.0, min(all_vals) - 0.05)
        ymax = min(1.0, max(all_vals) + 0.05)
        ax.set_ylim(ymin, ymax)
        
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    
    # Remove top and right borders for cleaner look
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # Create Custom Legend
    # Note: We use the `colors` list defined at the top of the function
    legend_elements = [
        plt.Line2D([0], [0], marker='o', color='w', label='Default minimal',
                   markerfacecolor=colors[0], markersize=8),
        plt.Line2D([0], [0], marker='o', color='w', label='Robust selection',
                   markerfacecolor=colors[1], markersize=8),
        plt.Line2D([0], [0], marker='o', color='w', label='Stability selection',
                   markerfacecolor=colors[2], markersize=8),
        # Legend entry for the Mean Marker
        plt.Line2D([0], [0], marker='D', color='w', label='Mean ± 95% CI',
                   markerfacecolor='gray', markeredgecolor='black', markersize=6),
    ]

    ax.legend(
        handles=legend_elements,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.15),
        ncol=4,
        frameon=False,
        fontsize=10
    )
    
    # Ensure output directory exists
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    fig.tight_layout()
    print(f"Saving figure to {OUT_PATH}")
    fig.savefig(OUT_PATH, bbox_inches="tight", dpi=300)
    plt.close(fig)


def main() -> None:
    by_ds = load_results(DATA_PATH)
    if not by_ds:
        print("No data found to plot.")
        return
    plot_swarm(by_ds)


if __name__ == "__main__":
    main()