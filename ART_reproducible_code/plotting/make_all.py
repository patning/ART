"""Regenerate the 15 code-generated figures used by the current manuscript."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import runpy


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, help="Exported full-run summaries; default: published summaries.")
    args = parser.parse_args()
    if args.results:
        os.environ["ART_RESULTS_DIR"] = str(args.results.resolve())
    from .paths import ROOT, RESULTS, OUTPUT
    import matplotlib
    matplotlib.use("Agg")
    import numpy as np
    if RESULTS == ROOT / "results/published":
        manifest = json.loads((RESULTS / "manifest.json").read_text())
        for name, record in manifest.items():
            if sha(RESULTS / name) != record["release_sha256"]:
                raise RuntimeError("Published summary changed: " + name)
    payload = json.loads((RESULTS / "followup.json").read_text())
    mechanism = json.loads((RESULTS / "mechanism.json").read_text())
    for module in ("appearance", "ablation_budget", "components", "calibration",
                   "grid_and_samples", "additional"):
        with matplotlib.rc_context():
            runpy.run_module("plotting." + module, run_name="__main__")
    with matplotlib.rc_context():
        from . import diagnostics
        primary = {a["regime"]: a["point_estimates"]["pooled"]["nmse"]
                   for a in payload["visual"]["analyses"] if a["condition"] == "q_only"}
        diagnostics.covariance_geometry(OUTPUT)
        diagnostics.selection(payload, OUTPUT)
        diagnostics.fallback(payload, primary, OUTPUT)
    with matplotlib.rc_context():
        from .followup_intervals import figures
        figures(payload["visual"], payload["calibration"], payload["stress"],
                payload["plan"], OUTPUT)
    with matplotlib.rc_context():
        from .mechanism_pairs import current_figure
        current_figure(mechanism, OUTPUT)
    expected = ["art_appearance_paired_main2", "art_ablation_budget_main2",
                "art_components_compact_main2", "art_calibration_response_main2",
                "art_grid_resolution_main2", "art_sample_anisotropy_main2",
                "art_component_effects_v8", "art_validation_budget_v8",
                "art_planning_followup_v7", "art_covariance_geometry",
                "art_selection_branches", "art_fallback_tradeoff",
                "visual_intervals_v7", "stress_winding_v7", "current_paired_effects"]
    files = {name + ".pdf": sha(OUTPUT / "figures" / (name + ".pdf")) for name in expected}
    report = dict(status="complete", figures=files,
                  inputs={name: sha(RESULTS / name) for name in
                          ("followup.json", "mechanism.json", "ablations.json")},
                  scope="Rendering saved summaries; no training or bootstrap rerun. "
                        "The manuscript's two introductory PNG illustrations are in the arXiv bundle.",
                  dependencies=dict(python=platform.python_version(), numpy=np.__version__,
                                    matplotlib=matplotlib.__version__))
    (OUTPUT / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Generated {len(files)} figures in {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
