"""Export completed fresh-run summaries for the manuscript plotting commands."""
import json
from pathlib import Path

from experiments.appearance import runtime

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text())


def main():
    runtime.verify_protocol(read(runtime.PROTOCOL))
    runtime.verify_prior_v6()
    reports = ROOT / "outputs/appearance/reports"
    visual, calibration, stress = [read(reports / name) for name in
                                  ("summary.json", "calibration_summary.json", "stress_summary.json")]
    mechanism = read(ROOT / "outputs/mechanism/reports/summary.json")
    ablations = read(ROOT / "outputs/ablations/summary.json")
    for name, value in zip(("appearance", "calibration", "stress", "mechanism", "ablations"),
                           (visual, calibration, stress, mechanism, ablations)):
        if value.get("status") != "complete":
            raise RuntimeError("Incomplete study: " + name)
    if visual["completed_analyses"] != 12 or calibration["datasets"] != 30 or stress["completed_fits"] != 400:
        raise RuntimeError("Full study outputs are required; smoke results cannot be exported as paper results.")
    payload = dict(
        provenance=dict(scope="Fresh portable reproduction", protocol_sha256=runtime.digest(runtime.PROTOCOL)),
        visual={k: visual[k] for k in ("status", "analysis_mode", "analyses", "primary_decision",
                                      "paired_appearance", "secondary_descriptive")},
        selection={reg: value["selected_branch_counts"] for reg, value in visual["mechanism_selection"].items()},
        calibration={k: calibration[k] for k in ("status", "datasets", "cells", "classification", "aggregation")},
        stress={k: stress[k] for k in ("status", "expected_fits", "completed_fits", "cells", "interpretation")},
        plan=read(runtime.PROTOCOL)["plan"],
    )
    destination = ROOT / "outputs/exported_results"
    for name, value in (("followup.json", payload), ("mechanism.json", mechanism), ("ablations.json", ablations)):
        runtime.atomic_json(destination / name, value)
    print(f"Exported summaries to {destination.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
