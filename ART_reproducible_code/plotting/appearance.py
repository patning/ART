from .paths import ROOT, RESULTS, OUTPUT
"""Plot all paired primary appearance-study blocks and the frozen pooled NMSEs.

Run: python3 render_appearance_main2.py
Uses saved results only; no fitting or statistical inference is rerun.
"""
from pathlib import Path
import hashlib
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter
import numpy as np

SETTINGS = ("rotating", "combined", "rotating_appearance", "combined_appearance")
METHODS = (("cwm", "CWM", "#b64b36"),
           ("adaptive_transport", "ART", "#16689b"))


def main():
    payload = (RESULTS / "followup.json").read_bytes()

    data = json.loads(payload)
    points = {a["regime"]: a["point_estimates"]
              for a in data["visual"]["analyses"] if a["condition"] == "q_only"}
    assert set(points) == set(SETTINGS)
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 10,
        "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": .7, "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    fig, axes = plt.subplots(1, 4, figsize=(6.5, 2.6))
    fig.subplots_adjust(left=.075, right=.985, bottom=.27, top=.76, wspace=.48)
    blocks = np.arange(1, 11)
    pooled_x = 14
    for col, (ax, setting) in enumerate(zip(axes, SETTINGS)):
        point = points[setting]
        seeds = sorted(point["per_seed"], key=lambda s: s["seed"])
        assert [s["seed"] for s in seeds] == data["plan"]["primary_seeds"][setting]
        assert len(seeds) == point["independent_datasets"] == 10
        values = {m: np.array([s["metrics"]["nmse"][m] for s in seeds])
                  for m, _, _ in METHODS}
        pooled = {m: point["pooled"]["nmse"][m] for m, _, _ in METHODS}
        assert all(np.isfinite(v).all() for v in values.values())
        assert all(np.isfinite(v) for v in pooled.values())
        wins = int(np.count_nonzero(values["adaptive_transport"] < values["cwm"]))
        assert 0 <= wins <= len(seeds)

        # Fixed horizontal offsets expose near ties; NMSE values are unchanged.
        for block, cwm, art in zip(blocks, values["cwm"], values["adaptive_transport"]):
            ax.plot([block - .28, block + .28], [cwm, art],
                    color="#aab2b9", linewidth=.8, zorder=2)
        ax.vlines(pooled_x, pooled["cwm"], pooled["adaptive_transport"],
                  color="#697782", linewidth=1.3, zorder=2)
        for method, _, color in METHODS:
            offset = -.28 if method == "cwm" else .28
            ax.scatter(blocks + offset, values[method], s=7.5, color=color,
                       edgecolors="none", zorder=3)
            ax.scatter([pooled_x], [pooled[method]], s=58, color=color,
                       edgecolors="white", linewidths=.65, zorder=4)
        ax.axvline(11.7, color="#d4d8dc", linewidth=.6, linestyle="--")
        ax.set_xlim(.2, 15.8)
        ax.set_xticks([1, 5, 10, pooled_x], ["1", "5", "10", "Pooled"])
        ax.set_xlabel("Seed block", labelpad=4)
        if col < 2:
            ax.set_ylim(.26, .91)
            ax.set_yticks([.3, .5, .7, .9])
            ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
        else:
            ax.set_ylim(.756, .847)
            ax.set_yticks([.76, .78, .80, .82, .84])
            ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        if col in (0, 2):
            ax.set_ylabel("Physical NMSE", labelpad=3)
        ax.set_title("Rotation" if col % 2 == 0 else "Gain + rotation",
                     fontsize=10, pad=7)
        ax.text(.5, .97, f"{wins}/10 favor ART", transform=ax.transAxes,
                ha="center", va="top", fontsize=8)
        ax.grid(axis="y", alpha=.16, linewidth=.5, zorder=0)
        ax.tick_params(length=2.5, pad=2)
        print(f"{setting}: {wins}/10 blocks favor ART; "
              f"pooled CWM={pooled['cwm']:.8f}, ART={pooled['adaptive_transport']:.8f}")

    for left_col, label in ((0, "Persistent appearance"), (2, "Changing appearance")):
        left = axes[left_col].get_position().x0
        right = axes[left_col + 1].get_position().x1
        fig.text((left + right) / 2, .96, label, ha="center", va="top",
                 fontsize=10, fontweight="bold")
    handles = [Line2D([], [], marker="o", color=color, linestyle="none",
                      markersize=4, label=label) for _, label, color in METHODS]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .015),
               ncol=2, frameon=False, fontsize=8, handletextpad=.4, columnspacing=2)
    output = OUTPUT / "figures" / "art_appearance_paired_main2.pdf"
    fig.savefig(output, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUTPUT / "figure_previews/art_appearance_paired_main2.png", dpi=200)
    plt.close(fig)
    print(f"Rendered 80 block-level dots and 8 pooled dots: {output.name}")


if __name__ == "__main__":
    main()
