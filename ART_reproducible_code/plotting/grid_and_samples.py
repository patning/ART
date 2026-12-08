from .paths import ROOT, RESULTS, OUTPUT
"""Render ART/CWM grid and sample studies with legible, shared plot typography."""
from pathlib import Path
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

cells = json.loads((RESULTS / "followup.json").read_text())["stress"]["cells"]
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10,
    "axes.labelsize": 10, "xtick.labelsize": 10, "ytick.labelsize": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})

def render(study):
    is_grid = study == "grid"
    fig, axes = plt.subplots(2, 4, figsize=(6.5, 3.8 if is_grid else 4.2))
    designs = ([(delta, budget) for delta in (0.1, 0.5)
                for budget in ("fixed_per_action", "approximately_fixed_total")]
               if is_grid else [(delta, None) for delta in (0, 0.05, 0.1, 0.5)])
    key = "G" if is_grid else "n_train"
    ticks = [9, 17, 33, 65] if is_grid else [16, 64, 128, 512]
    used = set()
    for row, mechanism in enumerate(("rotation", "gain_rotation")):
        for col, (delta, budget) in enumerate(designs):
            ax = axes[row, col]
            records = sorted([
                r for r in cells
                if r["case"]["mechanism"] == mechanism and r["case"]["delta"] == delta
                and any((p["panel"] == "grid_budget" and p["budget"] == budget)
                        if is_grid else p["panel"] == "sample_anisotropy"
                        for p in r["case"]["panels"])
            ], key=lambda r: r["case"][key])
            assert [r["case"][key] for r in records] == ticks
            used.update(r["case"]["case_id"] for r in records)
            for method, label, color, marker in [
                ("adaptive_transport", "ART", "#16689b", "o"),
                ("cwm", "CWM", "#b64b36", "s"),
            ]:
                ax.errorbar(
                    [r["case"][key] for r in records],
                    [r["metrics"][method]["nmse_mean"] for r in records],
                    yerr=[r["metrics"][method]["nmse_seed_sd"] for r in records],
                    marker=marker, ms=3.5, lw=1.15, capsize=2.5,
                    color=color, label=label,
                )
            title = rf"$\delta={delta:g}$"
            if not is_grid:
                ax.set_xscale("log", base=2)
            ax.set_title(title if row == 0 else "", fontsize=10, fontweight="bold", pad=7,
                         linespacing=1.15)
            ax.set_xticks(ticks, [str(t) for t in ticks])
            plt.setp(ax.get_xticklabels(), rotation=45, ha="right",
                     rotation_mode="anchor")
            ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
            if col == 0:
                ax.set_ylabel("NMSE", labelpad=3, fontsize=8)
            ax.grid(alpha=0.18, linewidth=0.5)
            ax.tick_params(length=3, pad=2, labelsize=8)
            if row == 0:
                ax.tick_params(axis="x", which="both", bottom=is_grid, labelbottom=False)
    assert len(used) == (28 if is_grid else 32)
    fig.subplots_adjust(left=0.14, right=0.985,
                        bottom=0.22,
                        top=0.80 if is_grid else 0.87,
                        wspace=0.56, hspace=0.35 if is_grid else 0.25)
    for row, label in enumerate(("Rotation", "Gain + rotation")):
        pos = axes[row, 0].get_position()
        fig.text(0.018, (pos.y0 + pos.y1) / 2, label, rotation=90,
                 ha="center", va="center", fontsize=10,
                 fontweight="bold")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.015),
               ncol=2, frameon=False, fontsize=10, handlelength=2.2,
               columnspacing=2.2)
    name = "art_grid_resolution_main2" if is_grid else "art_sample_anisotropy_main2"
    fig.savefig(OUTPUT / "figures" / f"{name}.pdf",
                metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUTPUT / "figure_previews" / f"{name}.png", dpi=190)
    plt.close(fig)
    print(f"Rendered {len(used)} distinct cells in eight panels: {name}.pdf")


render("grid")
render("samples")
