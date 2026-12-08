from .paths import ROOT, RESULTS, OUTPUT
"""Render five core component ablations from the saved mechanism-study results.

The full nine-ablation appendix figure is unchanged. No new inference is run.
"""
from pathlib import Path
import hashlib
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COMPONENTS = (
    ("no_rotation", "No rotation adaptation"),
    ("no_gain", "No gain adaptation"),
    ("no_map_calibration", "No map calibration"),
    ("no_readout_weighting", "No readout-noise weighting"),
    ("no_shared_numerator", "No shared-error numerator"),
)
PANELS = (
    ("rotating", "Rotation", 10, (-.035, .475), [0, .2, .4]),
    ("additive", "Additive", 10, (-.006, .08), [0, .04, .08]),
    ("gain", "Gain", 5, (-.007, .09), [0, .04, .08]),
    ("isotropic", "Spherical", 5, (-.08, .04), [-.08, 0, .04]),
)


def main():
    raw = (RESULTS / "ablations.json").read_bytes()

    data = json.loads(raw)
    assert data["status"] == "complete"
    lookup = {(r["regime"], r["condition"], r["variant"]): r for r in data["results"]}
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8,
        "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.spines.left": False, "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    fig, axes = plt.subplots(1, 4, figsize=(6.5, 1.55), sharey=True)
    fig.subplots_adjust(left=.27, right=.972, bottom=.25, top=.76, wspace=.38)
    plotted = []
    for col, (ax, (regime, title, n, limits, ticks)) in enumerate(zip(axes, PANELS)):
        ax.axvline(0, color=".5", linewidth=.7, linestyle="--", zorder=1)
        for row, (variant, label) in enumerate(COMPONENTS):
            r = lookup[regime, "q_only", variant]
            delta = r["delta_vs_ART"]
            lo, hi = r["pointwise_95"]
            assert r["n"] == n and np.isfinite([delta, lo, hi]).all() and lo <= hi
            assert np.isclose(r["nmse"] - lookup[regime, "q_only", "ART"]["nmse"],
                              delta, atol=1e-12, rtol=0)
            assert limits[0] <= min(lo, delta) <= max(hi, delta) <= limits[1]
            ax.hlines(row, lo, hi, color="#16689b", linewidth=1.1, zorder=2)
            ax.plot(delta, row, "o", color="#16689b", markersize=3, zorder=3)
            plotted.append((regime, variant, delta, lo, hi))
        ax.set_yticks(range(len(COMPONENTS)), [label for _, label in COMPONENTS])
        ax.set_ylim(4.5, -.5)
        ax.set_xlim(*limits)
        ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
        ax.set_title(f"{title}\n({n} datasets)", fontsize=8, pad=6, linespacing=1.1)
        ax.tick_params(axis="y", length=0, pad=6, labelleft=(col == 0))
        ax.tick_params(axis="x", length=2.5, pad=2)
        ax.grid(axis="y", alpha=.12, linewidth=.5)
    fig.supxlabel("NMSE change (ablation − full ART)", fontsize=8, y=.035, x=.625)
    assert len(plotted) == 20
    fig.savefig(OUTPUT / "figures" / "art_components_compact_main2.pdf",
                metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUTPUT / "figure_previews/art_components_compact_main2.png", dpi=200)
    plt.close(fig)
    print("Validated and rendered 20 contrasts with saved pointwise 95% intervals.")


if __name__ == "__main__":
    main()
