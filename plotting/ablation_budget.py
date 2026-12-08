from .paths import ROOT, RESULTS, OUTPUT
"""Render the saved covariance-budget results as a vertical pair for Figure 4."""
from pathlib import Path
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator

rows = json.loads((RESULTS / "ablations.json").read_text())["results"]
lookup = {(r["regime"], r["condition"], r["variant"]): r for r in rows}
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 10,
    "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})
fig, axes = plt.subplots(2, 1, figsize=(2.795, 3.35))
for ax, regime, title in zip(axes, ("rotating", "gain"),
                              ("Anisotropic rotation", "Positive gain")):
    ns = [16, 32, 64, 128]
    values = [lookup[regime, "q_only", f"train_{n}" if n < 128 else "ART"]["nmse"]
              for n in ns]
    ax.plot(ns, values, "o-", color="#2166a5", markersize=3.5, label="ART")
    ax.axhline(lookup[regime, "q_only", "CWM"]["nmse"],
               linestyle="--", color="#666666", label="CWM")
    ax.set(xscale="log", xticks=ns, xticklabels=ns, title=title,
           ylabel="Physical NMSE")
    ax.xaxis.set_minor_locator(NullLocator())
    ax.tick_params(length=3, pad=2)
axes[1].set_xlabel("Training events per action")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.56, .005),
           ncol=2, frameon=False, fontsize=8)
fig.subplots_adjust(left=.24, right=.98, top=.91, bottom=.22, hspace=.65)
fig.savefig(OUTPUT / "figures" / "art_ablation_budget_main2.pdf",
            metadata={"CreationDate": None, "ModDate": None})
fig.savefig(OUTPUT / "figure_previews/art_ablation_budget_main2.png", dpi=200)
plt.close(fig)
print("Rendered Figure 4 as two vertically stacked panels from saved results.")
