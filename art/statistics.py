"""Paired dataset/event bootstrap of frozen faithful-CWM evaluator outputs.

This module never fits or selects models.
Use --protocol FILE --output DIR; see statistics_notes.txt for the JSON contract.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import time

import numpy as np


STOP = False
METRICS = ("mse", "nmse", "r2")
SAMPLE_FIELDS = METRICS + ("variance_sum", "truth_sst", "queries")


def request_stop(*_):
    global STOP
    STOP = True


class BootstrapInterrupted(RuntimeError):
    """A complete chunk was saved; rerunning the same command resumes exactly."""


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def array_digest(array):
    array = np.ascontiguousarray(array)
    digest = hashlib.sha256(str((array.shape, array.dtype.str)).encode())
    digest.update(array.tobytes())
    return digest.hexdigest()


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def atomic_npz(path, **arrays):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _number(value):
    value = float(value)
    return value if np.isfinite(value) else None


def _relative_gain(reference, candidate):
    reference, candidate = np.asarray(reference), np.asarray(candidate)
    result = np.full(np.broadcast_shapes(reference.shape, candidate.shape), np.nan)
    np.divide(reference - candidate, reference, out=result, where=reference > 0)
    return result


def load_protocol(path):
    path = Path(path).resolve()
    protocol = json.loads(path.read_text())
    if protocol.get("schema_version") != 1:
        raise ValueError("Expected protocol schema_version=1")
    for key in ("regime", "condition", "datasets", "methods_manifest", "cwm_method",
                "ucst_method", "families", "rng_seeds", "replicates"):
        if key not in protocol:
            raise ValueError(f"Missing protocol field {key}")
    protocol = dict(protocol)
    for key, default in (("batch_size", 64), ("chunk_size", 2048), ("tie_atol", 0.0)):
        protocol.setdefault(key, default)
    for key in ("replicates", "batch_size", "chunk_size"):
        if not isinstance(protocol[key], int) or isinstance(protocol[key], bool) or protocol[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if not np.isfinite(protocol["tie_atol"]) or protocol["tie_atol"] < 0:
        raise ValueError("tie_atol must be finite and nonnegative")
    rng_seeds = protocol["rng_seeds"]
    if not rng_seeds or len(set(rng_seeds)) != len(rng_seeds):
        raise ValueError("At least one distinct bootstrap RNG seed is required")
    if any(not isinstance(s, int) or isinstance(s, bool) or s < 0 for s in rng_seeds):
        raise ValueError("RNG seeds must be nonnegative integers")
    entries = protocol["datasets"]
    if not entries or len({str(entry["seed"]) for entry in entries}) != len(entries):
        raise ValueError("Dataset seeds must be nonempty and distinct")
    if len(entries) < int(protocol.get("minimum_datasets", 1)):
        raise ValueError("Too few independent datasets for this protocol")
    resolve = lambda value: str((path.parent / value).resolve())
    protocol["methods_manifest"] = resolve(protocol["methods_manifest"])
    protocol["datasets"] = [dict(seed=e["seed"], path=resolve(e["path"])) for e in entries]
    if len({e["path"] for e in protocol["datasets"]}) != len(entries):
        raise ValueError("One evaluation file cannot represent multiple independent datasets")
    return protocol


def load_manifest(path):
    value = json.loads(Path(path).read_text())
    rows = value["methods"] if isinstance(value, dict) else value
    result = {}
    for row in rows:
        name = row["name"]
        if not isinstance(name, str) or not name or name in result:
            raise ValueError("Manifest method names must be unique nonempty strings")
        item = dict(row)
        if "same_k" not in item and "sameK" in item:
            item["same_k"] = item["sameK"]
        for key in ("deployable", "oracle", "same_k"):
            if not isinstance(item.get(key), bool):
                raise ValueError(f"Manifest {name}/{key} must be a boolean")
        if item["deployable"] and item["oracle"]:
            raise ValueError(f"Oracle {name} cannot also be deployable")
        result[name] = item
    if not result:
        raise ValueError("The methods manifest is empty")
    return result


def validate_families(protocol, manifest):
    cwm, ucst = protocol["cwm_method"], protocol["ucst_method"]
    if cwm == ucst or cwm not in manifest or ucst not in manifest:
        raise ValueError("CWM and UCST must be distinct manifest methods")
    for name in (cwm, ucst):
        if not manifest[name]["deployable"] or manifest[name]["oracle"]:
            raise ValueError("Primary CWM and UCST must be deployable, non-oracle methods")
    if not protocol["families"]:
        raise ValueError("Provide explicit frozen comparison families")
    for label, family in protocol["families"].items():
        direction = family["direction"]
        if direction not in ("cwm_minus_method", "method_minus_ucst"):
            raise ValueError(f"Invalid family direction {label}/{direction}")
        names = family["comparators"]
        if not names or len(set(names)) != len(names):
            raise ValueError(f"Empty or duplicated family {label}")
        if len(names) != int(family.get("expected_size", len(names))):
            raise ValueError(f"Family {label} has the wrong frozen size")
        reference = cwm if direction == "cwm_minus_method" else ucst
        if reference in names:
            raise ValueError(f"Family {label} contains a self comparison")
        for name in names + [reference]:
            if name not in manifest or not manifest[name]["deployable"] or manifest[name]["oracle"]:
                raise ValueError(f"Inferential family {label} includes a non-deployable/oracle method {name}")
            if family.get("require_same_k", False) and not manifest[name]["same_k"]:
                raise ValueError(f"Family {label} requires the same-everything-except-K flag: {name}")


def load_datasets(entries, methods):
    """Load query losses and sufficient statistics; preserve whole event clusters.

    A common fixed truth origin improves numerical conditioning without changing
    pooled or resampled centered SST. Dataset event/query counts may differ.
    """
    datasets, source_files, origin = [], [], None
    for entry in entries:
        path = Path(entry["path"]).resolve()
        before = file_hash(path)
        with np.load(path, allow_pickle=False) as stored:
            truth = np.asarray(stored["truth"], dtype=np.float64)
            variance = np.asarray(stored["variance"], dtype=np.float64)
            if truth.ndim != 3 or truth.shape[-1] != 2 or min(truth.shape[:2]) <= 0:
                raise ValueError(f"Expected truth[E,K,2] in {path}")
            if variance.shape != truth.shape[:2]:
                raise ValueError(f"Expected variance[E,K] in {path}")
            if not np.isfinite(truth).all() or not np.isfinite(variance).all() or np.any(variance < 0):
                raise ValueError(f"Nonfinite truth/variance or negative variance in {path}")
            losses = []
            for method in methods:
                value = np.asarray(stored["methodloss_" + method], dtype=np.float64)
                if value.shape != variance.shape or not np.isfinite(value).all() or np.any(value < 0):
                    raise ValueError(f"Invalid squared physical loss {path}/{method}")
                losses.append(value.copy())
        if before != file_hash(path):
            raise RuntimeError(f"Input changed while loading: {path}")
        source_files.append(dict(seed=entry["seed"], path=str(path), sha256=before))
        if origin is None:
            origin = truth[0, 0].copy()
        centered = truth - origin
        events, alternatives = variance.shape
        query_losses = np.stack(losses, axis=-1)
        event_losses = query_losses.sum(axis=1)
        # Columns: method SSEs, sum variance, two truth sums, truth sum of squares, n.
        event_totals = np.column_stack((
            event_losses, variance.sum(axis=1), centered.sum(axis=1),
            np.square(centered).sum(axis=(1, 2)), np.full(events, alternatives),
        ))
        if not np.isfinite(event_totals).all():
            raise ValueError(f"Overflow in sufficient statistics for {path}")
        datasets.append(dict(seed=entry["seed"], events=events, alternatives=alternatives,
                             queries=events * alternatives, event_totals=event_totals,
                             query_losses=query_losses, truth_origin=origin.copy()))
    if not datasets:
        raise ValueError("No datasets supplied")
    return datasets, source_files


def metrics_from_totals(totals, method_count):
    totals = np.asarray(totals, dtype=np.float64)
    losses = totals[:, :method_count]
    variance = totals[:, method_count]
    sums = totals[:, method_count + 1:method_count + 3]
    sumsquares = totals[:, method_count + 3]
    n = totals[:, method_count + 4]
    if np.any(n <= 0):
        raise ValueError("A pooled/resampled statistic has no queries")
    correction = np.square(sums).sum(axis=1) / n
    raw_sst = sumsquares - correction
    tolerance = 64 * np.finfo(np.float64).eps * np.maximum(1., np.abs(sumsquares) + correction)
    if np.any(raw_sst < -tolerance):
        raise ValueError("Materially negative centered truth SST")
    sst = np.maximum(raw_sst, 0.)
    nmse = np.full_like(losses, np.nan)
    r2 = np.full_like(losses, np.nan)
    np.divide(losses, variance[:, None], out=nmse, where=variance[:, None] > 0)
    np.divide(losses, sst[:, None], out=r2, where=sst[:, None] > 0)
    r2 = 1. - r2
    return dict(mse=losses / n[:, None], nmse=nmse, r2=r2,
                variance_sum=variance, truth_sst=sst, queries=n)


def pooled_metrics(datasets, methods):
    total = sum((d["event_totals"].sum(axis=0) for d in datasets))
    return {key: value[0] for key, value in metrics_from_totals(total[None, :], len(methods)).items()}


def bootstrap_batch(datasets, methods, count, generator):
    """Exact grouped dataset-then-event bootstrap, paired over all methods.

    If dataset s occurs m times, adding its m independent event multinomials is
    exactly Multinomial(m*E_s, 1/E_s). Alternatives never receive separate weights.
    """
    if count <= 0:
        raise ValueError("Positive batch count required")
    size = len(datasets)
    outer = generator.multinomial(size, np.full(size, 1. / size), size=count)
    totals = np.zeros((count, len(methods) + 5), dtype=np.float64)
    for index, dataset in enumerate(datasets):
        events = dataset["events"]
        for multiplicity in np.unique(outer[:, index]):
            if multiplicity == 0:
                continue
            rows = np.flatnonzero(outer[:, index] == multiplicity)
            weights = generator.multinomial(int(multiplicity) * events,
                                            np.full(events, 1. / events), size=len(rows))
            totals[rows] += weights @ dataset["event_totals"]
    return metrics_from_totals(totals, len(methods))


def _verify_chunks(directory, checkpoint, methods):
    expected = 0
    for chunk in checkpoint["chunks"]:
        if chunk["start"] != expected or chunk["end"] <= expected:
            raise RuntimeError("Noncontiguous committed bootstrap chunks")
        path = directory / chunk["file"]
        if file_hash(path) != chunk["sha256"]:
            raise RuntimeError(f"Changed/corrupted committed bootstrap chunk {path}")
        with np.load(path, allow_pickle=False) as stored:
            for key in SAMPLE_FIELDS:
                shape = (chunk["end"] - chunk["start"], len(methods)) if key in METRICS else (chunk["end"] - chunk["start"],)
                if stored[key].shape != shape:
                    raise ValueError(f"Invalid saved bootstrap shape {path}/{key}")
        expected = chunk["end"]
    if expected != checkpoint["completed_replicates"]:
        raise RuntimeError("Checkpoint count disagrees with committed chunks")


def checkpointed_bootstrap(datasets, methods, output, *, seed, replicates,
                           batch_size=64, chunk_size=2048, source_files=(),
                           analysis_identity=None, max_new_chunks=None):
    if min(replicates, batch_size, chunk_size) <= 0:
        raise ValueError("Replicate, batch and chunk counts must be positive")
    if max_new_chunks is not None and max_new_chunks <= 0:
        raise ValueError("max_new_chunks must be positive when supplied")
    directory = Path(output) / f"bootstrap_rng{seed}"
    directory.mkdir(parents=True, exist_ok=True)
    configuration = dict(
        schema_version=1, algorithm="paired_dataset_event_multinomial_v1",
        rng_seed=int(seed), bit_generator="PCG64", numpy_version=np.__version__,
        replicates=int(replicates), batch_size=int(batch_size), chunk_size=int(chunk_size),
        methods=list(methods), source_files=list(source_files), analysis_identity=analysis_identity,
        script_sha256=file_hash(__file__), datasets=[dict(
            seed=d["seed"], events=d["events"], alternatives=d["alternatives"],
            event_totals_sha256=array_digest(d["event_totals"])) for d in datasets],
    )
    config_hash = identity(configuration)
    configuration_path = directory / "configuration.json"
    checkpoint_path = directory / "checkpoint.json"
    generator = np.random.Generator(np.random.PCG64(seed))
    if configuration_path.exists():
        if identity(json.loads(configuration_path.read_text())) != config_hash:
            raise RuntimeError(f"Bootstrap inputs/configuration changed; choose a new output directory: {directory}")
    else:
        atomic_json(configuration_path, configuration)
    if checkpoint_path.exists():
        checkpoint = json.loads(checkpoint_path.read_text())
        if checkpoint["config_hash"] != config_hash:
            raise RuntimeError("Checkpoint belongs to another analysis configuration")
        _verify_chunks(directory, checkpoint, methods)
        generator.bit_generator.state = checkpoint["rng_state"]
    else:
        checkpoint = dict(config_hash=config_hash, completed_replicates=0,
                          target_replicates=replicates, rng_state=generator.bit_generator.state,
                          elapsed_seconds=0., chunks=[], status="checkpointed")
        atomic_json(checkpoint_path, checkpoint)
    done = int(checkpoint["completed_replicates"])
    if done > replicates:
        raise RuntimeError("Checkpoint exceeds requested replicate count")
    began, previous_elapsed, new_chunks = time.perf_counter(), checkpoint["elapsed_seconds"], 0
    while done < replicates:
        if STOP:
            raise BootstrapInterrupted("Stop requested; latest committed checkpoint is resumable")
        size = min(chunk_size, replicates - done)
        batches = [bootstrap_batch(datasets, methods, min(batch_size, size - begin), generator)
                   for begin in range(0, size, batch_size)]
        values = {key: np.concatenate([b[key] for b in batches], axis=0) for key in SAMPLE_FIELDS}
        filename = f"chunk_{done:08d}_{done + size:08d}.npz"
        atomic_npz(directory / filename, **values)
        checkpoint["chunks"].append(dict(file=filename, start=done, end=done + size,
                                          sha256=file_hash(directory / filename)))
        done += size
        new_chunks += 1
        checkpoint.update(completed_replicates=done, rng_state=generator.bit_generator.state,
                          elapsed_seconds=previous_elapsed + time.perf_counter() - began,
                          status="complete" if done == replicates else "checkpointed")
        atomic_json(checkpoint_path, checkpoint)
        print(f"bootstrap rng={seed} completed={done}/{replicates}", flush=True)
        if done < replicates and (STOP or (max_new_chunks is not None and new_chunks >= max_new_chunks)):
            raise BootstrapInterrupted("Complete chunk saved; resume with the same protocol/output")
    _verify_chunks(directory, checkpoint, methods)
    parts = {key: [] for key in SAMPLE_FIELDS}
    for chunk in checkpoint["chunks"]:
        with np.load(directory / chunk["file"], allow_pickle=False) as stored:
            for key in SAMPLE_FIELDS:
                parts[key].append(np.asarray(stored[key], dtype=np.float64))
    return {key: np.concatenate(value, axis=0) for key, value in parts.items()}, checkpoint


def _interval(values, tails=(.025, .975)):
    values = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(values)
    return dict(
        interval=np.quantile(values[finite], tails, method="linear").tolist() if finite.any() else None,
        defined_draws=int(finite.sum()), undefined_draws=int((~finite).sum()),
        conditional_on_defined_statistic=bool((~finite).any()),
    )


def point_summary(datasets, methods, protocol, manifest):
    points = pooled_metrics(datasets, methods)
    cwm, ucst = methods.index(protocol["cwm_method"]), methods.index(protocol["ucst_method"])
    seeds = []
    for dataset in datasets:
        metric = pooled_metrics([dataset], methods)
        seeds.append(dict(seed=dataset["seed"], events=dataset["events"], queries=dataset["queries"],
                          metrics={key: {name: _number(metric[key][j]) for j, name in enumerate(methods)} for key in METRICS},
                          cwm_minus_ucst_mse=float(metric["mse"][cwm] - metric["mse"][ucst]),
                          cwm_minus_ucst_nmse=_number(metric["nmse"][cwm] - metric["nmse"][ucst]),
                          ucst_minus_cwm_r2=_number(metric["r2"][ucst] - metric["r2"][cwm]),
                          relative_mse_reduction=_number(_relative_gain(metric["mse"][cwm], metric["mse"][ucst]))))
    differences = np.concatenate([(d["query_losses"][..., cwm] - d["query_losses"][..., ucst]).ravel() for d in datasets])
    tolerance = float(protocol["tie_atol"])
    wins, ties, losses = (int(np.sum(differences > tolerance)), int(np.sum(np.abs(differences) <= tolerance)),
                          int(np.sum(differences < -tolerance)))
    seed_mse = np.asarray([s["cwm_minus_ucst_mse"] for s in seeds])
    seed_nmse = np.asarray([np.nan if s["cwm_minus_ucst_nmse"] is None else s["cwm_minus_ucst_nmse"] for s in seeds])
    seed_r2 = np.asarray([np.nan if s["ucst_minus_cwm_r2"] is None else s["ucst_minus_cwm_r2"] for s in seeds])
    seed_relative = np.asarray([np.nan if s["relative_mse_reduction"] is None else s["relative_mse_reduction"] for s in seeds])
    scalar_summary = lambda a: dict(mean=_number(a.mean()), median=_number(np.median(a))) if np.isfinite(a).all() else dict(mean=None, median=None, reason="At least one undefined seed statistic")
    dataset_metrics = {metric: {name: scalar_summary(np.asarray([
        np.nan if s["metrics"][metric][name] is None else s["metrics"][metric][name] for s in seeds
    ])) for name in methods} for metric in METRICS}
    return dict(
        regime=protocol["regime"], condition=protocol["condition"], methods=list(methods),
        independent_datasets=len(datasets), method_metadata=manifest,
        pooled={key: {name: _number(points[key][j]) for j, name in enumerate(methods)} for key in METRICS},
        pooled_denominators={key: _number(points[key]) for key in ("variance_sum", "truth_sst", "queries")},
        truth_computational_origin=datasets[0]["truth_origin"].tolist(), per_seed=seeds,
        equal_dataset_metric_summaries=dataset_metrics,
        cwm_vs_ucst=dict(
            pooled_mse_improvement=float(points["mse"][cwm] - points["mse"][ucst]),
            pooled_nmse_improvement=_number(points["nmse"][cwm] - points["nmse"][ucst]),
            pooled_r2_gain=_number(points["r2"][ucst] - points["r2"][cwm]),
            pooled_relative_mse_reduction=_number(_relative_gain(points["mse"][cwm], points["mse"][ucst])),
            equal_dataset_mse_improvement=scalar_summary(seed_mse),
            equal_dataset_nmse_improvement=scalar_summary(seed_nmse),
            equal_dataset_r2_gain=scalar_summary(seed_r2),
            equal_dataset_relative_mse_reduction=scalar_summary(seed_relative),
            median_query_squared_error_improvement=float(np.median(differences)),
            mean_query_squared_error_improvement=float(differences.mean()),
            ucst_query_win_fraction=wins / len(differences), query_tie_fraction=ties / len(differences),
            cwm_query_win_fraction=losses / len(differences),
            counts=dict(ucst_wins=wins, ties=ties, cwm_wins=losses, queries=len(differences)),
            tie_absolute_tolerance=tolerance,
            interpretation="Positive improvements and R2 gains favor UCST. Seed medians average queries within each dataset first; query median pools individual query differences."),
        metric_definitions=dict(mse="Sum of squared 2-D physical errors / number of alternative queries; no division by two.",
                                nmse="Sum of squared physical errors / sum of evaluator variance[E,K].",
                                r2="1 - SSE / sum ||truth - pooled global truth mean||^2; pooled R2 is not the mean of per-seed R2."),
    )


def interval_summary(datasets, methods, values, protocol, seed):
    points = pooled_metrics(datasets, methods)
    lookup = {name: j for j, name in enumerate(methods)}
    families = {}
    for label, family in protocol["families"].items():
        names, direction = family["comparators"], family["direction"]
        tail = .05 / (2 * len(names))
        comparisons = {}
        for name in names:
            baseline, candidate = ((protocol["cwm_method"], name) if direction == "cwm_minus_method"
                                   else (name, protocol["ucst_method"]))
            b, c = lookup[baseline], lookup[candidate]
            result = dict(baseline=baseline, candidate=candidate,
                          positive_means=f"{candidate} improves on {baseline}", metrics={})
            for metric in METRICS:
                # R2 has the opposite orientation to a loss.
                sign = -1. if metric == "r2" else 1.
                sample = sign * (values[metric][:, b] - values[metric][:, c])
                point = sign * (points[metric][b] - points[metric][c])
                result["metrics"][metric] = dict(
                    quantity="paired_r2_gain" if metric == "r2" else "paired_loss_reduction",
                    estimate=_number(point), paired_CI95=_interval(sample),
                    simultaneous_CI95=_interval(sample, (tail, 1 - tail)),
                )
            relative = _relative_gain(values["mse"][:, b], values["mse"][:, c])
            result["relative_mse_reduction"] = dict(
                estimate=_number(_relative_gain(points["mse"][b], points["mse"][c])),
                paired_CI95=_interval(relative), simultaneous_CI95=_interval(relative, (tail, 1 - tail)))
            comparisons[name] = result
        families[label] = dict(
            specification=family, size=len(names), tail_probability=tail,
            expected_draws_per_tail=len(values["mse"]) * tail,
            multiplicity_scope="This named family, metric, regime and condition only; no implicit joint adjustment across families, metrics, regimes or conditions.",
            procedure="Two-sided Bonferroni-adjusted paired percentile intervals; linear quantiles.",
            comparisons=comparisons,
        )
    return dict(
        regime=protocol["regime"], condition=protocol["condition"], rng_seed=seed,
        replicates=len(values["mse"]), independent_datasets=len(datasets),
        dataset_seeds=[d["seed"] for d in datasets], families=families,
        marginal_metric_CI95={metric: {name: _interval(values[metric][:, j]) for j, name in enumerate(methods)} for metric in METRICS},
        undefined_replicates={metric: int((~np.isfinite(values[metric])).any(axis=1).sum()) for metric in METRICS},
        resampling="Independent datasets first; whole events within each selected dataset; retain every alternative and pair all methods.",
        caveat="Bootstrap draws do not increase the independent dataset count. Percentile/Bonferroni intervals are approximate, not finite-sample guarantees. Undefined statistics are explicitly counted; their intervals condition on defined draws.",
    )


def monte_carlo_stability(summaries):
    first = summaries[0]
    result = dict(rng_seeds=[s["rng_seed"] for s in summaries], families={},
                  interpretation="Independent RNG streams assess bootstrap Monte Carlo variability only; scientific datasets are unchanged and streams are not pooled.")
    for family, detail in first["families"].items():
        result["families"][family] = {}
        for name in detail["comparisons"]:
            result["families"][family][name] = {}
            for metric in METRICS:
                intervals = [s["families"][family]["comparisons"][name]["metrics"][metric]["simultaneous_CI95"]["interval"] for s in summaries]
                finite = all(v is not None for v in intervals)
                array = np.asarray(intervals, dtype=np.float64) if finite else None
                result["families"][family][name][metric] = dict(
                    simultaneous_intervals_by_rng={str(s["rng_seed"]): v for s, v in zip(summaries, intervals)},
                    endpoint_range=np.ptp(array, axis=0).tolist() if finite else None,
                    all_streams_positive_lower=bool(np.all(array[:, 0] > 0)) if finite else None,
                )
    return result


def run_analysis(protocol_path, output, *, max_new_chunks=None, dry_run=False):
    protocol_path, output = Path(protocol_path).resolve(), Path(output).resolve()
    protocol = load_protocol(protocol_path)
    manifest = load_manifest(protocol["methods_manifest"])
    validate_families(protocol, manifest)
    methods = list(manifest)
    if dry_run:
        return dict(protocol=protocol, methods=methods, output=str(output), checkpointed=True)
    datasets, sources = load_datasets(protocol["datasets"], methods)
    signature = dict(protocol=protocol, protocol_file_sha256=file_hash(protocol_path),
                     manifest_file_sha256=file_hash(protocol["methods_manifest"]), source_files=sources,
                     script_sha256=file_hash(__file__), numpy_version=np.__version__)
    output.mkdir(parents=True, exist_ok=True)
    signature_path = output / "analysis_configuration.json"
    if signature_path.exists() and identity(json.loads(signature_path.read_text())) != identity(signature):
        raise RuntimeError("Output directory belongs to changed inputs/protocol/code; choose a new output directory")
    atomic_json(signature_path, signature)
    points = point_summary(datasets, methods, protocol, manifest)
    atomic_json(output / "point_estimates.json", points)
    summaries = []
    for seed in protocol["rng_seeds"]:
        values, checkpoint = checkpointed_bootstrap(
            datasets, methods, output, seed=seed, replicates=protocol["replicates"],
            batch_size=protocol["batch_size"], chunk_size=protocol["chunk_size"],
            source_files=sources, analysis_identity=identity(signature), max_new_chunks=max_new_chunks)
        summary = interval_summary(datasets, methods, values, protocol, seed)
        summary["checkpoint"] = dict(completed_replicates=checkpoint["completed_replicates"],
                                     config_hash=checkpoint["config_hash"], status=checkpoint["status"])
        atomic_json(output / f"intervals_rng{seed}.json", summary)
        summaries.append(summary)
    stability = monte_carlo_stability(summaries)
    atomic_json(output / "monte_carlo_stability.json", stability)
    result = dict(status="complete", regime=protocol["regime"], condition=protocol["condition"],
                  point_estimates=points, independent_rng_analyses=summaries, monte_carlo_stability=stability)
    atomic_json(output / "results.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-new-chunks", type=int, help="Resume-test hook; stop after this many newly committed chunks per stream")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.max_new_chunks is not None and args.max_new_chunks <= 0:
        parser.error("--max-new-chunks must be positive")
    for name in ("SIGTERM", "SIGUSR1"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), request_stop)
    try:
        result = run_analysis(args.protocol, args.output, max_new_chunks=args.max_new_chunks, dry_run=args.dry_run)
    except BootstrapInterrupted as error:
        print(str(error), flush=True)
        return 75
    if args.dry_run:
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        print("FAITHFUL_CWM_STATISTICS_COMPLETE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
