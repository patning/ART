from .paths import ROOT, RESULTS, OUTPUT
"""Render Figure 14 with 8pt titles and y labels at the draft's text width."""
from pathlib import Path
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .followup_intervals import MODE_LABELS, REGIMES

# LaTeX includes this 12-inch canvas at the document's 6.5-inch text width.
FONT_SCALE = 12 / 6.5


def main():
    cells = json.loads((RESULTS / "followup.json").read_text())["calibration"]["cells"]
    fig, axes = plt.subplots(3, 4, figsize=(12, 8), squeeze=False)
    for i, (mode, mode_label) in enumerate(MODE_LABELS.items()):
        for j, (regime, title) in enumerate(REGIMES.items()):
            ax = axes[i, j]
            for cN in (.5, 1., 2.):
                rows = sorted(
                    [r for r in cells if r["regime"] == regime and r["mode"] == mode
                     and r["condition"] == "q_only" and r["cN"] == cN],
                    key=lambda r: r["cB"],
                )
                assert [r["cB"] for r in rows] == [0, .5, 1, 2]
                values = [r["paired_delta_nmse_vs_original_baseline"]["adaptive_transport"]["mean"]
                          for r in rows]
                ax.plot([r["cB"] for r in rows],
                        [np.nan if v is None else -v for v in values],
                        "-o", ms=3, label=f"cN={cN:g}")
            ax.axhline(0, color=".5", lw=.6)
            ax.grid(alpha=.15)
            ax.set_xticks([0, .5, 1, 2])
            if i == 0:
                ax.set_title(title, fontsize=8 * FONT_SCALE,
                             loc="right" if regime == "isotropic" else "center")
            if j == 0:
                ax.set_ylabel(f"{mode_label}: baseline minus\ncell NMSE",
                              fontsize=8 * FONT_SCALE)
            if i == 2:
                ax.set_xlabel("cB")
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUTPUT / "figures" / "art_calibration_response_main2.pdf",
                metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUTPUT / "figure_previews/art_calibration_response_main2.png", dpi=100)
    plt.close(fig)


if __name__ == "__main__":
    main()
