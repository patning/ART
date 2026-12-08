"""Frozen-protocol analysis for four paired visual follow-up settings.

Run from the repository root: analyze.py --stage primary|secondary|appearance|all --protocol FILE.
This script never chooses a model, comparator, seed, or regime from its results.
"""
from __future__ import annotations

import argparse
import copy
import csv
from contextlib import contextmanager
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CWM = "cwm"
UCST = "adaptive_transport"
GUARD = "uncertainty_guarded"


def _statistics():
    spec = importlib.util.spec_from_file_location("faithful_cwm_statistics", ROOT / "art/statistics.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


STATS = _statistics()


def _appearance():
    spec = importlib.util.spec_from_file_location("paired_visual_appearance", HERE / "paired_appearance.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


APPEARANCE = _appearance()


def read_json(path):
    return json.loads(Path(path).read_text())


def _protocol_digest(value):
    # Matches runtime.object_digest; raw protocol file SHA is recorded separately.
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _resolve_artifacts(frozen, override, smoke):
    default = ROOT / "outputs/appearance" / "smoke" if smoke else frozen.get("artifact_root", ROOT / "outputs/appearance")
    path = Path(override or default).resolve()
    if not path.is_relative_to(ROOT / "outputs"):
        raise ValueError("Analysis files must remain under the repository outputs directory")
    if smoke and path != (ROOT / "outputs/appearance" / "smoke").resolve():
        raise ValueError("Smoke analysis must use the isolated outputs/appearance/smoke root")
    if not smoke and path == (ROOT / "outputs/appearance" / "smoke").resolve():
        raise ValueError("Confirmation analysis cannot use the smoke artifact root")
    return path


def load_frozen(path, artifacts=None, smoke=False):
    path = Path(path).resolve()
    frozen = read_json(path)
    if "plan" not in frozen and not smoke:
        raise ValueError("Frozen protocol must embed the complete plan")
    if "plan" in frozen:
        hashes = frozen.get("analysis_source_hashes", {})
        for name in ("analyze.py", "statistics.py", "paired_appearance.py"):
            if hashes.get(name) != STATS.file_hash((ROOT / "art/statistics.py" if name == "statistics.py" else HERE / name)):
                raise RuntimeError("Missing or changed frozen analysis source: " + name)
        # Validate fitted code/dependencies, not only the analysis executable.
        if __package__:
            from .runtime import verify_protocol
        else:
            from runtime import verify_protocol
        verify_protocol(frozen)
    plan = copy.deepcopy(frozen.get("plan", frozen))
    if plan.get("primary_condition") != "q_only":
        raise ValueError("This frozen analysis implements the declared q_only primary condition")
    if set(plan["conditions"]) != {"q_only", "joint", "u_only"}:
        raise ValueError("Unexpected condition registry")
    if set(plan["primary_seeds"]) != {"rotating", "combined", "rotating_appearance", "combined_appearance"} or plan["control_seeds"]:
        raise ValueError("Expected four preregistered primary visual settings and no control datasets")
    seeds=list(plan["primary_seeds"].values())
    if any(value!=seeds[0] for value in seeds[1:]):
        raise ValueError("Visual settings must use the same paired seed blocks")
    if len(plan["strong_matched"])!=12 or len(set(plan["strong_matched"]))!=12:
        raise ValueError("Expected all twelve frozen strong matched comparators")
    if smoke:
        plan["primary_seeds"] = {name: plan["smoke_seeds"][name] for name in plan["primary_seeds"]}
        plan["control_seeds"] = {name: plan["smoke_seeds"][name] for name in plan["control_seeds"]}
        plan["statistics"].update(primary_replicates=128, secondary_replicates=128,
                                  primary_rng_seeds=[7], control_rng_seeds=[7], secondary_rng_seeds=[7],
                                  minimum_datasets=1, chunk_size=64, batch_size=16)
    plan["analysis_mode"] = "smoke_validation_only" if smoke else "confirmation"
    return frozen, plan, _resolve_artifacts(frozen, artifacts, smoke)


def specifications(plan):
    settings = plan["statistics"]
    all_seeds = dict(plan["primary_seeds"], **plan["control_seeds"])
    records = []
    for regime, seeds in all_seeds.items():
        for condition in plan["conditions"]:
            if condition == plan["primary_condition"] and regime in plan["primary_seeds"]:
                stage, replicates, streams = "primary", settings["primary_replicates"], settings["primary_rng_seeds"]
            else:
                stage, replicates, streams = "secondary", settings["secondary_replicates"], settings["secondary_rng_seeds"]
            records.append(dict(regime=regime, condition=condition, seeds=list(seeds), stage=stage,
                                replicates=replicates, rng_seeds=streams))
    return records


def _input_status(artifacts, specification, binding):
    missing = []
    for seed in specification["seeds"]:
        stem = f"{specification['regime']}_s{seed}"
        manifest = artifacts / "manifests" / (stem + ".json")
        if not manifest.exists():
            missing.append(dict(seed=seed, path=str(manifest), reason="Dataset completion manifest missing"))
        else:
            value = read_json(manifest)
            if value.get("status") != "complete":
                missing.append(dict(seed=seed, path=str(manifest), reason="Dataset manifest not complete"))
            elif bool(value.get("smoke", False)) != (binding["analysis_mode"] == "smoke_validation_only"):
                raise RuntimeError("Dataset smoke/confirmation mode mismatch: " + str(manifest))
            elif binding["analysis_mode"] == "confirmation" and value.get("protocol_sha256") != binding["frozen_protocol_object_sha256"]:
                raise RuntimeError("Dataset belongs to a different canonical frozen protocol: " + str(manifest))
        evaluation = artifacts / "eval_private" / f"{stem}_{specification['condition']}.npz"
        if not evaluation.exists():
            missing.append(dict(seed=seed, path=str(evaluation), reason="Evaluation input missing"))
    return missing


def make_protocol(plan, artifacts, specification, manifest):
    deployable = [name for name, item in manifest.items()
                  if item["deployable"] and not item["oracle"] and name != CWM]
    required = {CWM, UCST, GUARD, *plan["strong_matched"]}
    if not required.issubset(manifest):
        raise ValueError("Manifest missing a frozen primary, guard, or strong-family method")
    protocol = dict(
        schema_version=1, regime=specification["regime"], condition=specification["condition"],
        datasets=[dict(seed=seed, path=str(artifacts / "eval_private" /
                    f"{specification['regime']}_s{seed}_{specification['condition']}.npz"))
                  for seed in specification["seeds"]],
        minimum_datasets=plan["statistics"]["minimum_datasets"],
        methods_manifest=str(artifacts / "methods_manifest.json"),
        cwm_method=CWM, ucst_method=UCST,
        families=dict(
            deployable=dict(direction="cwm_minus_method", comparators=deployable,
                            require_same_k=False, expected_size=len(deployable)),
            strong_matched=dict(direction="method_minus_ucst", comparators=list(plan["strong_matched"]),
                                 expected_size=len(plan["strong_matched"]), require_same_k=True),
        ),
        rng_seeds=list(specification["rng_seeds"]), replicates=specification["replicates"],
        chunk_size=plan["statistics"]["chunk_size"], batch_size=plan["statistics"]["batch_size"],
        tie_atol=0.0,
        analysis_scope="Each family/metric/regime/condition separately; no cross-regime simultaneous confidence claim.",
    )
    STATS.validate_families(protocol, manifest)
    return protocol


def _analysis_path(artifacts, specification):
    return artifacts / "statistics" / f"{specification['regime']}_{specification['condition']}"


def _protocol_path(artifacts, specification):
    return artifacts / "statistical_protocols" / f"{specification['regime']}_{specification['condition']}.json"


@contextmanager
def output_lock(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def prepare_protocols(frozen_path, frozen, plan, artifacts):
    with output_lock(artifacts / "statistical_protocols" / ".prepare.lock"):
        return _prepare_protocols_unlocked(frozen_path, frozen, plan, artifacts)


def _prepare_protocols_unlocked(frozen_path, frozen, plan, artifacts):
    manifest_path = artifacts / "methods_manifest.json"
    manifest = STATS.load_manifest(manifest_path)
    records = specifications(plan)
    configurations = [make_protocol(plan, artifacts, item, manifest) for item in records]
    binding = dict(
        schema_version=1, frozen_protocol_path=str(Path(frozen_path).resolve()),
        frozen_protocol_sha256=STATS.file_hash(frozen_path),
        frozen_protocol_object_sha256=_protocol_digest(frozen),
        analysis_mode=plan["analysis_mode"],
        analysis_source_hashes=frozen.get("analysis_source_hashes", {
            name: STATS.file_hash((ROOT / "art/statistics.py" if name == "statistics.py" else HERE / name)) for name in ("analyze.py", "statistics.py", "paired_appearance.py")}),
        methods_manifest_sha256=STATS.file_hash(manifest_path), configurations=configurations,
        proportional_harm_definition="candidate pooled NMSE / CWM pooled NMSE - 1; pointwise paired percentile CI95 per RNG",
        primary_method=UCST,
        decision_rules=plan["decision_rules"],
    )
    directory = artifacts / "statistical_protocols"
    directory.mkdir(parents=True, exist_ok=True)
    identity_path = directory / "analysis_identity.json"
    if identity_path.exists() and read_json(identity_path) != binding:
        raise RuntimeError("Frozen statistical protocol or methods manifest changed")
    if not identity_path.exists():
        STATS.atomic_json(identity_path, binding)
    for item, configuration in zip(records, configurations):
        path = _protocol_path(artifacts, item)
        if path.exists() and read_json(path) != configuration:
            raise RuntimeError("Statistical protocol differs from the frozen generated configuration: " + str(path))
        if not path.exists():
            STATS.atomic_json(path, configuration)
    return records, manifest, binding


def _check_completed_result(output, protocol_path):
    result_path = output / "results.json"
    if not result_path.exists():
        return None
    result = read_json(result_path)
    if result.get("status") != "complete":
        return None
    configuration = read_json(output / "analysis_configuration.json")
    if configuration["protocol"] != STATS.load_protocol(protocol_path):
        raise RuntimeError("Completed statistics do not match the frozen protocol")
    for key, path in (("protocol_file_sha256", protocol_path),
                      ("manifest_file_sha256", configuration["protocol"]["methods_manifest"]),
                      ("script_sha256", ROOT / "art/statistics.py")):
        if configuration[key] != STATS.file_hash(path):
            raise RuntimeError("Completed statistics have changed input/source identity: " + key)
    for source in configuration["source_files"]:
        if STATS.file_hash(source["path"]) != source["sha256"]:
            raise RuntimeError("Evaluation input changed after statistics: " + source["path"])
    return result


def proportional_harm(output, result, candidates=(UCST, GUARD)):
    """Use existing paired draws; do not fit, resample, or change the comparator set."""
    point = result["point_estimates"]["pooled"]["nmse"]
    answer = {}
    for candidate in candidates:
        answer[candidate] = dict(
            definition="candidate pooled NMSE / CWM pooled NMSE - 1; positive means harm",
            estimate=(point[candidate] / point[CWM] - 1.) if point[CWM] is not None and point[CWM] > 0 and point[candidate] is not None else None,
            by_rng={},
        )
    for stream in result["independent_rng_analyses"]:
        rng = stream["rng_seed"]
        directory = output / f"bootstrap_rng{rng}"
        configuration = read_json(directory / "configuration.json")
        checkpoint = read_json(directory / "checkpoint.json")
        if checkpoint["status"] != "complete" or checkpoint["completed_replicates"] != stream["replicates"]:
            raise RuntimeError("Proportional harm requires the complete declared bootstrap stream")
        if checkpoint["config_hash"] != STATS.identity(configuration):
            raise RuntimeError("Bootstrap configuration digest mismatch")
        methods = configuration["methods"]
        STATS._verify_chunks(directory, checkpoint, methods)
        columns = [methods.index(name) for name in (CWM, *candidates)]
        chunks = []
        for chunk in checkpoint["chunks"]:
            with np.load(directory / chunk["file"], allow_pickle=False) as stored:
                chunks.append(np.asarray(stored["nmse"][:, columns], dtype=np.float64))
        values = np.concatenate(chunks, axis=0)
        for column, candidate in enumerate(candidates, 1):
            samples = np.full(len(values), np.nan)
            valid = np.isfinite(values[:, 0]) & np.isfinite(values[:, column]) & (values[:, 0] > 0)
            samples[valid] = values[valid, column] / values[valid, 0] - 1.
            interval = STATS._interval(samples)
            upper = interval["interval"][1] if interval["interval"] is not None else None
            answer[candidate]["by_rng"][str(rng)] = dict(
                paired_pointwise_CI95=interval,
                upper_bound_at_most_10_percent=bool(upper <= .10) if upper is not None and interval["undefined_draws"] == 0 else None,
            )
    return answer


def _positive_interval(stream, family, method, metric, simultaneous=False):
    kind = "simultaneous_CI95" if simultaneous else "paired_CI95"
    interval = stream["families"][family]["comparisons"][method]["metrics"][metric][kind]
    return bool(interval["interval"][0] > 0) if interval["interval"] is not None and interval["undefined_draws"] == 0 else None


def decision_report(completed, plan):
    if plan.get("analysis_mode") == "smoke_validation_only":
        return dict(status="smoke_validation_only", decision="smoke_validation_only", components={},
                    interpretation="Reduced-budget execution validation only. No scientific go/no-go decision or confirmation claim.")
    all_seeds = plan["primary_seeds"]
    report = dict(status="pending", decision="pending_fresh_confirmation",
                  frozen_rules=plan["decision_rules"], primary_method=UCST,
                  components={}, regime_conclusions={},
                  claim_scope="Each family/metric/regime/condition separately; no joint cross-setting confidence or universal superiority claim. Ten independent seed blocks are paired across four settings; forty fitted models are not forty independent replications. Results concern this matched CWM adaptation, encoder and factual-data budget.",
                  counterfactual_selection="Prohibited. Fresh counterfactual scores never choose the geometry branch, calibration, hyperparameters, stopping step or included seeds.")
    for regime, seeds in all_seeds.items():
        record = completed.get((regime, plan["primary_condition"]))
        if record is None:
            report["regime_conclusions"][regime] = "pending"
            continue
        point = record["result"]["point_estimates"]
        streams = record["result"]["independent_rng_analyses"]
        expected_rng = plan["statistics"]["primary_rng_seeds"]
        complete_streams = len(expected_rng)==2 and [s["rng_seed"] for s in streams] == list(expected_rng)
        complete_datasets = [row['seed'] for row in point['per_seed']]==list(seeds)
        rows = {str(s["rng_seed"]): {
            name: _positive_interval(s, "strong_matched", name, "nmse", True)
            for name in plan["strong_matched"]} for s in streams}
        supported = {name: complete_streams and complete_datasets and all(row[name] is True for row in rows.values())
                     for name in plan["strong_matched"]}
        differences = [row["cwm_minus_ucst_nmse"] for row in point["per_seed"]]
        positive = sum(value is not None and value > 0 for value in differences)
        report["components"][regime+"_matched_advantage"] = dict(
            passed=all(supported.values()), simultaneous_nmse_positive_lower_by_rng=rows,
            supported_comparisons=supported, positive_datasets_vs_cwm=positive,
            expected_datasets=len(seeds), observed_datasets=len(differences),
            all_expected_seed_blocks_present=complete_datasets, both_prespecified_streams_complete=complete_streams,
            confidence="Comparator-minus-adaptive NMSE: two-sided Bonferroni paired percentile intervals over all twelve strong matched comparators, positive lower endpoint in each declared RNG stream.")
        report["regime_conclusions"][regime] = (
            "superior_to_each_declared_strong_comparator_in_this_regime" if all(supported.values())
            else "cwm_improvement_supported_but_not_all_strong_comparators" if supported[CWM]
            else "adaptive_superiority_over_cwm_not_supported")
    if all(value != "pending" for value in report["regime_conclusions"].values()):
        report["status"] = "complete"
        report["decision"] = "per_setting_confirmation_complete_no_pooled_superiority_decision"
    report["interpretation"] = (
        "The selected mechanism is evaluated without a regime oracle. Report each regime, all competitors, null/harmful results and selected branches. "
        "A positive interval against fixed UCST supports the revision relative to that comparator; it does not establish superiority over CWM or the strongest existing methods. "
        "Failure to establish harm is not equivalence or a no-harm guarantee. The four settings are never pooled as independent datasets. No model changes follow from these scores.")
    return report


def secondary_descriptive(artifacts, plan):
    answer = {}
    for regime, seeds in dict(plan["primary_seeds"], **plan["control_seeds"]).items():
        entry = dict(expected_seeds=seeds, feature_reports={}, missing_feature_reports=[],
                     planning_per_seed={}, missing_planning=[], feature_ucst=plan["feature_ucst"])
        pooled = {}
        for seed in seeds:
            feature = artifacts / "reports" / f"{regime}_s{seed}_secondary.json"
            if feature.exists():
                entry["feature_reports"][str(seed)] = dict(path=str(feature), sha256=STATS.file_hash(feature), report=read_json(feature))
            else:
                entry["missing_feature_reports"].append(seed)
            planning = artifacts / "eval_private" / f"{regime}_s{seed}_planning.npz"
            if not planning.exists():
                entry["missing_planning"].append(seed)
                continue
            by_method = {}
            with np.load(planning, allow_pickle=False) as stored:
                for field in stored.files:
                    if "__" not in field:
                        continue
                    method, metric = field.rsplit("__", 1)
                    if metric not in ("distance", "squared_distance", "regret", "success"):
                        continue
                    values = np.asarray(stored[field], dtype=np.float64)
                    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
                        raise ValueError("Invalid planning metric: " + str(planning) + "/" + field)
                    if metric == "success" and not np.isin(values, [0., 1.]).all():
                        raise ValueError("Planning success must be binary")
                    if metric != "success" and np.any(values < -1e-10):
                        raise ValueError("Negative distance/regret in planning report")
                    by_method.setdefault(method, {})[metric] = dict(mean=float(values.mean()), events=len(values))
                    pooled.setdefault(method, {}).setdefault(metric, []).append(values)
            if not by_method:
                raise ValueError("Planning NPZ contains no recognized metric arrays: " + str(planning))
            entry["planning_per_seed"][str(seed)] = dict(path=str(planning), sha256=STATS.file_hash(planning), methods=by_method)
        entry["planning_pooled_descriptive"] = {
            method: {metric: dict(mean=float(np.concatenate(parts).mean()), events=sum(map(len, parts)))
                     for metric, parts in fields.items()} for method, fields in pooled.items()}
        entry["status"] = "complete" if not entry["missing_feature_reports"] and not entry["missing_planning"] else "pending_or_partial"
        entry["inference"] = "Descriptive only; no planning/feature significance claim, no additional independent seeds inferred from queries, and no feature-space UCST result under Option 2."
        answer[regime] = entry
    return answer


def oracle_descriptive(artifacts, plan):
    """Separate privileged diagnostics, never entries in statistical families."""
    report, csv_rows = {}, []
    for regime, seeds in dict(plan["primary_seeds"], **plan["control_seeds"]).items():
        per_seed, missing, by_method = {}, [], {}
        for seed in seeds:
            path = artifacts / "reports" / f"{regime}_s{seed}_{plan['primary_condition']}.json"
            if not path.exists():
                missing.append(seed)
                continue
            rows = [row for row in read_json(path).get("metrics", []) if row["method"].startswith("oracle_")]
            per_seed[str(seed)] = dict(source=str(path), sha256=STATS.file_hash(path), metrics=rows)
            for row in rows:
                by_method.setdefault(row["method"], []).append(row)
                csv_rows.append(dict(regime=regime, condition=plan["primary_condition"], seed=seed,
                                     aggregation="per_dataset", method=row["method"], datasets=1,
                                     mse=row.get("mse"), nmse=row.get("nmse"), r2=row.get("r2")))
        means = {}
        for method, rows in by_method.items():
            metrics = {key: float(np.mean([row[key] for row in rows]))
                       if all(row.get(key) is not None and np.isfinite(row[key]) for row in rows) else None
                       for key in ("mse", "nmse", "r2")}
            means[method] = dict(datasets=len(rows), equal_dataset_means=metrics)
            csv_rows.append(dict(regime=regime, condition=plan["primary_condition"], seed="",
                                 aggregation="equal_dataset_mean", method=method, datasets=len(rows), **metrics))
        report[regime] = dict(status="complete" if not missing else "pending_or_partial",
                             expected_seeds=seeds, missing_reports=missing, per_seed=per_seed,
                             equal_dataset_summary=means,
                             interpretation="Privileged evaluator diagnostics only, reported separately without confidence intervals. Equal-dataset mean R2 is not pooled R2. NMSE values are taken from the condition report and retain that report's normalization.")
    return report, csv_rows


def mechanism_selection_descriptive(artifacts, plan):
    """Report the already-frozen factual selection, never choose from test scores."""
    answer = {}
    for regime, seeds in dict(plan["primary_seeds"], **plan["control_seeds"]).items():
        rows, counts, missing = [], {}, []
        for seed in seeds:
            path = artifacts / "public" / f"{regime}_s{seed}_frozen.json"
            if not path.exists():
                missing.append(seed)
                continue
            frozen = read_json(path)
            if frozen.get("counterfactual_targets_seen_for_fitting") is not False:
                raise RuntimeError("Public fit lacks its factual-only declaration: "+str(path))
            selection = frozen["transport"].get("adaptive")
            if selection is None:
                raise RuntimeError("Public fit lacks adaptive selection diagnostics: "+str(path))
            branch = selection.get("selected_branch", selection.get("selected_model", "unspecified"))
            counts[str(branch)] = counts.get(str(branch), 0)+1
            rows.append(dict(seed=seed, source=str(path), sha256=STATS.file_hash(path),
                             adaptive=selection))
        answer[regime] = dict(status="complete" if not missing else "pending_or_partial",
                              expected_datasets=len(seeds), missing_seeds=missing,
                              selected_branch_counts=counts, per_seed=rows,
                              interpretation="Factual model selection was frozen before counterfactual evaluation. These frequencies describe behavior; they do not establish counterfactual identifiability.")
    return answer


def _csv(path, fields, rows):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _tex(value):
    text = str(value)
    return "".join({"\\": r"\textbackslash{}", "_": r"\_", "&": r"\&", "%": r"\%", "#": r"\#", "{": r"\{", "}": r"\}"}.get(ch, ch) for ch in text)


def _format(value):
    return "--" if value is None else f"{value:.6g}"


def export_tables(directory, completed):
    metrics, seed_rows, interval_rows = [], [], []
    for (regime, condition), record in completed.items():
        result = record["result"]
        point = result["point_estimates"]
        for method in point["methods"]:
            metadata = point["method_metadata"][method]
            metrics.append(dict(regime=regime, condition=condition, method=method,
                                deployable=metadata["deployable"], oracle=metadata["oracle"], same_k=metadata["same_k"],
                                mse=point["pooled"]["mse"][method], nmse=point["pooled"]["nmse"][method], r2=point["pooled"]["r2"][method]))
            for seed in point["per_seed"]:
                seed_rows.append(dict(regime=regime, condition=condition, seed=seed["seed"], method=method,
                                      mse=seed["metrics"]["mse"][method], nmse=seed["metrics"]["nmse"][method], r2=seed["metrics"]["r2"][method]))
        for stream in result["independent_rng_analyses"]:
            for family, content in stream["families"].items():
                for comparator, comparison in content["comparisons"].items():
                    for metric, estimate in comparison["metrics"].items():
                        for scope in ("paired_CI95", "simultaneous_CI95"):
                            ci = estimate[scope]["interval"]
                            interval_rows.append(dict(
                                regime=regime, condition=condition, rng_seed=stream["rng_seed"], family=family,
                                comparator=comparator, baseline=comparison["baseline"], candidate=comparison["candidate"],
                                metric=metric, quantity=estimate["quantity"], scope=scope,
                                estimate=estimate["estimate"], lower=ci[0] if ci else None, upper=ci[1] if ci else None,
                                undefined_draws=estimate[scope]["undefined_draws"],
                            ))
    _csv(directory / "method_metrics.csv", ["regime", "condition", "method", "deployable", "oracle", "same_k", "mse", "nmse", "r2"], metrics)
    _csv(directory / "per_seed_metrics.csv", ["regime", "condition", "seed", "method", "mse", "nmse", "r2"], seed_rows)
    _csv(directory / "family_intervals.csv", ["regime", "condition", "rng_seed", "family", "comparator", "baseline", "candidate", "metric", "quantity", "scope", "estimate", "lower", "upper", "undefined_draws"], interval_rows)
    lines = ["% Generated from completed frozen analyses only. Requires \\usepackage{longtable}.",
             "% Oracle rows are diagnostics. No joint cross-regime confidence claim.",
             r"\begin{longtable}{lllrrr}", r"Regime & Condition & Method & MSE & NMSE & $R^2$ \\", r"\hline", r"\endhead"]
    for row in metrics:
        name = row["method"] + (" (oracle)" if row["oracle"] else "")
        lines.append(" & ".join([_tex(row["regime"]), _tex(row["condition"]), _tex(name),
                                  _format(row["mse"]), _format(row["nmse"]), _format(row["r2"])]) + r" \\")
    if not metrics:
        lines.append(r"\multicolumn{6}{c}{Confirmation statistics pending.} \\")
    lines.append(r"\end{longtable}")
    temporary = directory / "metrics_table.tex.tmp"
    temporary.write_text("\n".join(lines) + "\n")
    temporary.replace(directory / "metrics_table.tex")


def report(artifacts, plan, records, binding):
    with output_lock(artifacts / "reports" / ".global_report.lock"):
        return _report_unlocked(artifacts, plan, records, binding)


def _report_unlocked(artifacts, plan, records, binding):
    completed, analyses = {}, []
    for item in records:
        missing = _input_status(artifacts, item, binding)
        path = _analysis_path(artifacts, item)
        result = None if missing else _check_completed_result(path, _protocol_path(artifacts, item))
        row = dict(regime=item["regime"], condition=item["condition"], expected_seeds=item["seeds"],
                   status="complete" if result is not None else "pending", missing_inputs=missing,
                   statistics_path=str(path / "results.json"))
        if result is not None:
            record = dict(result=result, proportional_harm=proportional_harm(path, result))
            completed[(item["regime"], item["condition"])] = record
            row.update(point_estimates=result["point_estimates"], proportional_harm=record["proportional_harm"],
                       monte_carlo_stability=result["monte_carlo_stability"],
                       families_by_rng={str(s["rng_seed"]): s["families"] for s in result["independent_rng_analyses"]})
        analyses.append(row)
    decision = decision_report(completed, plan)
    secondary = secondary_descriptive(artifacts, plan)
    oracles, oracle_rows = oracle_descriptive(artifacts, plan)
    appearance = APPEARANCE.report(plan, artifacts, binding, STATS)
    summary = dict(
        schema_version=1, status="complete" if len(completed) == len(records) and all(v["status"] == "complete" for v in secondary.values()) and appearance['status']=='complete' else "partial_or_pending",
        analysis_mode=plan["analysis_mode"],
        analysis_identity=STATS.identity(binding), completed_analyses=len(completed), expected_analyses=len(records),
        primary_decision=decision, analyses=analyses, secondary_descriptive=secondary,
        oracle_diagnostics=oracles,
        paired_appearance=appearance,
        independent_visual_seed_blocks=len(next(iter(plan['primary_seeds'].values()))),
        fitted_visual_datasets=sum(map(len,plan['primary_seeds'].values())),
        mechanism_selection=mechanism_selection_descriptive(artifacts, plan),
        reproduction_scope="Matched adaptation of the published CWM correction with the requested existing frozen DINO features; original simulator benchmark suite not reproduced exactly.",
        interpretation="Compare residual rules only within the common fitted predictor/readout for same_k methods. Each setting is reported separately; the four settings share ten independent seed blocks and are not pooled as forty independent datasets. Feature-route and copying controls are separately labeled. Negative and null results remain part of the report.",
    )
    directory = artifacts / "reports"
    directory.mkdir(parents=True, exist_ok=True)
    STATS.atomic_json(directory / "summary.json", summary)
    export_tables(directory, completed)
    _csv(directory / "oracle_diagnostics.csv", ["regime", "condition", "seed", "aggregation", "method", "datasets", "mse", "nmse", "r2"], oracle_rows)
    _csv(directory / "decision_components.csv", ["component", "passed", "detail"],
         [dict(component=name, passed=value["passed"], detail=json.dumps(value, sort_keys=True))
          for name, value in decision["components"].items()])
    appearance_rows=[]
    for pair,value in appearance['pairs'].items():
        if value['status']!='complete':continue
        for stream in value['independent_rng_analyses']:
            for contrast,detail in stream['contrasts'].items():
                for scope in ['paired_CI95','simultaneous_CI95']:
                    ci=detail[scope]['interval']
                    appearance_rows.append(dict(pair=pair,condition=value['condition'],rng_seed=stream['rng_seed'],
                        contrast=contrast,estimate=detail['estimate'],scope=scope,lower=None if ci is None else ci[0],
                        upper=None if ci is None else ci[1],undefined_draws=detail[scope]['undefined_draws']))
    _csv(directory/'paired_appearance_intervals.csv',
         ['pair','condition','rng_seed','contrast','estimate','scope','lower','upper','undefined_draws'],appearance_rows)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("primary", "secondary", "appearance", "all", "report"))
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true", help="Isolated reduced-budget orchestration validation; never scientific confirmation")
    parser.add_argument("--artifacts", type=Path, help="Explicit alternate artifact root under outputs/; frozen source identities still required")
    args = parser.parse_args()
    frozen, plan, artifacts = load_frozen(args.protocol, args.artifacts, args.smoke)
    records, _, binding = prepare_protocols(args.protocol, frozen, plan, artifacts)
    for name in ("SIGTERM", "SIGUSR1"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), STATS.request_stop)
    if args.stage != "report":
        selected = [item for item in records if args.stage=='all' or item["stage"] == args.stage]
        required = [item for item in records if item['stage']=='primary'] if args.stage=='appearance' else selected
        missing = [dict(regime=item["regime"], condition=item["condition"], **entry)
                   for item in required for entry in _input_status(artifacts, item, binding)]
        if missing:
            raise RuntimeError("Stage requires all frozen datasets and completed input manifests: " + json.dumps(missing))
        try:
            for item in selected:
                STATS.run_analysis(_protocol_path(artifacts, item), _analysis_path(artifacts, item))
            if args.stage in ('appearance','all'):
                for configuration in APPEARANCE.configurations(plan,artifacts,binding):
                    with output_lock(APPEARANCE.output_path(artifacts,configuration)/'.analysis.lock'):
                        APPEARANCE.run_pair(configuration,STATS)
        except STATS.BootstrapInterrupted as error:
            print(str(error), flush=True)
            return 75
    summary = report(artifacts, plan, records, binding)
    print(json.dumps(dict(status=summary["status"], completed_analyses=summary["completed_analyses"],
                          primary_decision=summary["primary_decision"]["decision"],
                          report=str(artifacts / "reports" / "summary.json"))), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
