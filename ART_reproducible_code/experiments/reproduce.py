"""Print or execute the paper's ordered reproduction stages from this release."""
from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
STUDIES = ("mechanism", "appearance")


def prepare():
    """Bind fresh runs to this release, never to the original cluster identities."""
    provenance = json.loads((ROOT / "provenance.json").read_text())
    for study, original in zip(STUDIES, ("adaptive_transport_v6", "robustness_v7")):
        rt = importlib.import_module(f"experiments.{study}.runtime")
        names = ["analyze.py", "statistics.py"]
        if study == "appearance":
            names.append("paired_appearance.py")
        protocol = dict(
            schema_version=1, release_mode="fresh_portable_reproduction",
            original_study_protocol_sha256=provenance["original_protocols"][original],
            plan=json.loads((rt.HERE / "protocol_plan.json").read_text()),
            artifact_root=str(ROOT / "outputs" / study),
            source_hashes=rt.source_hashes(),
            analysis_source_hashes={name: rt.digest(rt.analysis_path(name)) for name in names},
        )
        if rt.PROTOCOL.exists():
            if json.loads(rt.PROTOCOL.read_text()) != protocol:
                raise RuntimeError("Existing run uses different sources, settings, or location. "
                                   "Start in a fresh copy of the release; existing results are preserved.")
        else:
            rt.atomic_json(rt.PROTOCOL, protocol)
        rt.verify_protocol(protocol)
        print(f"Verified {rt.PROTOCOL.relative_to(ROOT)}", flush=True)


def command(module, *args):
    return [sys.executable, "-m", module, *map(str, args)]


def commands(stage, smoke=False):
    if stage == "all":
        for part in ("mechanism", "appearance", "calibration", "stress", "ablations"):
            yield from commands(part, smoke)
        return
    if stage in STUDIES:
        plan = json.loads((ROOT / "experiments" / stage / "protocol_plan.json").read_text())
        seeds = plan["smoke_seeds"] if smoke else {**plan["primary_seeds"], **plan["control_seeds"]}
        options = ["--protocol", f"outputs/protocols/{stage}.json"] + (["--smoke"] if smoke else [])
        for phase in ("primary", "secondary"):
            for regime, values in seeds.items():
                for seed in values:
                    yield command(f"experiments.{stage}.runner", "--regime", regime,
                                  "--seed", seed, "--stage", phase, *options)
        phases = ("primary", "controls", "secondary", "report") if stage == "mechanism" else ("all",)
        for phase in phases:
            yield command(f"experiments.{stage}.analyze", "--stage", phase, *options)
    elif stage == "calibration":
        plan = json.loads((ROOT / "experiments/appearance/protocol_plan.json").read_text())
        seeds = plan["calibration_sensitivity"]["smoke_seeds" if smoke else "seeds"]
        options = ["--protocol", "outputs/protocols/appearance.json"] + (["--smoke"] if smoke else [])
        for phase in ("extract", "evaluate"):
            for regime, values in seeds.items():
                for seed in values:
                    yield command("experiments.appearance.calibration", "--stage", phase,
                                  "--regime", regime, "--seed", seed, *options)
        yield command("experiments.appearance.calibration", "--summarize", *options)
    elif stage == "stress":
        options = ["--protocol", "outputs/protocols/appearance.json"] + (["--smoke"] if smoke else [])
        yield command("experiments.appearance.stress", *options)
        yield command("experiments.appearance.stress", "--summarize", *options)
    elif stage == "ablations":
        if smoke:
            raise ValueError("Ablations require full mechanism and calibration-extraction outputs.")
        for index in range(10):
            yield command("experiments.ablations", "--index", index)
        yield command("experiments.ablations", "--summarize")
    elif stage == "figures":
        yield command("plotting.make_all")
    elif stage == "check":
        yield [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "check", "figures", *STUDIES,
                                        "calibration", "stress", "ablations", "all"))
    parser.add_argument("--run", action="store_true", help="Execute commands; otherwise only print them.")
    parser.add_argument("--smoke", action="store_true", help="Reduced technical check, not paper estimates.")
    args = parser.parse_args()
    if args.smoke and args.stage not in (*STUDIES, "calibration", "stress"):
        parser.error("--smoke is supported for mechanism, appearance, calibration, and stress.")
    if args.stage == "prepare":
        prepare()
        return
    jobs = list(commands(args.stage, args.smoke))
    if args.run and args.stage not in ("check", "figures"):
        prepare()
    for job in jobs:
        print(shlex.join(job), flush=True)
        if args.run:
            subprocess.run(job, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
