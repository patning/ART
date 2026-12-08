"""Shared portable paths; all generated files stay under outputs/."""
import os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
RESULTS = Path(os.environ.get("ART_RESULTS_DIR", str(ROOT / "results/published"))).resolve()
OUTPUT = ROOT / "outputs" / ("paper_figures" if RESULTS == ROOT / "results/published" else "rerun_figures")
for name in ("figures", "figure_previews"):
    (OUTPUT / name).mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "outputs/matplotlib_cache"))
