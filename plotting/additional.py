from .paths import ROOT, RESULTS, OUTPUT
"""Render additional manuscript figures from completed, frozen summaries.

Run from the release root. No fitting, model selection, or new inference.
"""
from pathlib import Path
import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator, PercentFormatter, MaxNLocator
import numpy as np

PAPER = OUTPUT
OUT = OUTPUT / "figure_previews"
OUT.mkdir(parents=True, exist_ok=True)
BLUE, RED = "#16689b", "#b64b36"
REGIMES = ["rotating", "additive", "gain", "isotropic"]
TITLES = ["Anisotropic rotation (10 fits)", "Additive disturbance (10 fits)",
          "Positive gain (5 fits)", "Spherical hidden rotation (5 fits)"]
COMPONENT_TITLES = ["Anisotropic rotation\n(10 fits)", "Additive disturbance\n(10 fits)",
                    "Positive gain\n(5 fits)", "Spherical hidden rotation\n(5 fits)"]
COMPONENTS = {
    "no_gain": "No gain adaptation",
    "no_rotation": "No rotation adaptation",
    "constant_geometry": "Constant geometry",
    "minimum_validation_score": "Minimum-score selection",
    "no_shared_numerator": "No shared-error numerator",
    "no_readout_weighting": "No readout-noise weighting",
    "no_guard": "No guard",
    "fixed_full": "Fixed full geometry",
    "no_map_calibration": "No map calibration",
}
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8,
    "axes.titlesize": 8.5, "axes.labelsize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})
ablation_path = RESULTS / "ablations.json"
planning_path = RESULTS / "followup.json"
ablation = json.loads(ablation_path.read_text())
planning = json.loads(planning_path.read_text())["visual"]
assert ablation["status"] == planning["status"] == "complete"
rows = ablation["results"]
lookup = {(r["regime"], r["condition"], r["variant"]): r for r in rows}
assert len(rows) == len(lookup) == 204
evidence = {"sources": {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in (ablation_path, planning_path)}, "figures": {}}


def record(regime, variant):
    r = lookup[regime, "q_only", variant]
    assert r["n"] == (10 if regime in REGIMES[:2] else 5)
    assert np.isfinite([r["nmse"], r["delta_vs_ART"], *r["pointwise_95"]]).all()
    assert r["pointwise_95"][0] <= r["pointwise_95"][1]
    assert np.isclose(r["nmse"] - lookup[regime, "q_only", "ART"]["nmse"],
                      r["delta_vs_ART"], rtol=0, atol=1e-12)
    return r


def save(fig, name, records):
    fig.savefig(PAPER / "figures" / (name + ".pdf"),
                metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUT / (name + ".png"), dpi=180)
    evidence["figures"][name] = records
    plt.close(fig)


# All nine component variants, including neutral and unfavorable results.
fig, axes = plt.subplots(2, 2, figsize=(6.5, 4.5), layout="constrained")
used = []
for ax, regime, title in zip(axes.flat, REGIMES, COMPONENT_TITLES):
    ax.axvline(0, color=".45", lw=.8, ls="--", zorder=1)
    for y, variant in enumerate(COMPONENTS):
        r = record(regime, variant)
        used.append(r)
        lo, hi = r["pointwise_95"]
        ax.hlines(y, lo, hi, color=BLUE, lw=1.2, zorder=2)
        ax.plot(r["delta_vs_ART"], y, "o", color=BLUE, ms=3.2, zorder=3)
    ax.set_yticks(range(len(COMPONENTS)), list(COMPONENTS.values()))
    ax.invert_yaxis()
    ax.set_title(title, loc="left")
    ax.set_xlabel("NMSE change vs. full ART")
    ax.xaxis.set_major_locator(MaxNLocator(4))
    ax.grid(axis="x", alpha=.15)
    ax.margins(x=.12, y=.07)
save(fig, "art_component_effects_v8", used)


# Validation budgets are fixed numerical values; the heterogeneous full budget
# is represented by a reference line, not a fictitious common x coordinate.
fig, axes = plt.subplots(2, 2, figsize=(6.5, 3.35), layout="constrained")
used = []
for ax, regime, title in zip(axes.flat, REGIMES, TITLES):
    values = [record(regime, f"validation_{n}") for n in (8, 16, 32)]
    used.extend(values)
    ax.axhline(0, color=".45", lw=.8, ls="--")
    ax.plot([8, 16, 32], [r["delta_vs_ART"] for r in values], "o-",
            color=BLUE, ms=3.5, lw=1)
    for n, r in zip((8, 16, 32), values):
        lo, hi = r["pointwise_95"]
        ax.vlines(n, lo, hi, color=BLUE, lw=1)
        ax.plot([n, n], [lo, hi], "_", color=BLUE, ms=5)
    ax.set(xscale="log", title=title, xlabel="Validation events per action",
           ylabel="NMSE change vs. full ART", xlim=(6.5, 39))
    ax.set_xticks([8, 16, 32], ["8", "16", "32"])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_locator(MaxNLocator(4))
    ax.grid(axis="y", alpha=.15)
save(fig, "art_validation_budget_v8", used)


# Descriptive planning comparison in every fresh follow-up setting.
settings = ["rotating", "combined", "rotating_appearance", "combined_appearance"]
setting_labels = ["Rotation / persistent", "Gain + rotation / persistent",
                  "Rotation / changing", "Gain + rotation / changing"]
fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.25), sharey=True,
                         layout="constrained")
used = []
for ax, metric, factor, xlabel in zip(
        axes, ["success", "regret"], [100, 1000],
        ["Planning success (higher is better)",
         r"Planning regret ($\times 10^{-3}$; lower is better)"]):
    for y, setting in enumerate(settings):
        result = planning["secondary_descriptive"][setting]
        assert result["status"] == "complete"
        assert not result["missing_planning"] and len(result["expected_seeds"]) == 10
        pooled = result["planning_pooled_descriptive"]
        values = []
        for method, label, color, marker in [
                ("cwm", "CWM", RED, "s"), ("adaptive_transport", "ART", BLUE, "o")]:
            entry = pooled[method][metric]
            assert entry["events"] == 20480 and np.isfinite(entry["mean"])
            per_seed = result["planning_per_seed"]
            raw = [per_seed[str(seed)]["methods"][method][metric]
                   for seed in result["expected_seeds"]]
            weighted = sum(r["events"] * r["mean"] for r in raw) / sum(r["events"] for r in raw)
            assert np.isclose(weighted, entry["mean"], rtol=0, atol=1e-12)
            value = factor * entry["mean"]
            values.append(value)
            ax.plot(value, y, marker, color=color, ms=4.5,
                    label=label if y == 0 else None, zorder=3)
            used.append({"setting": setting, "metric": metric, "method": label,
                         "mean": entry["mean"], "events": entry["events"], "seed_blocks": 10})
        ax.plot(values, [y, y], color=".65", lw=1, zorder=1)
    ax.set_yticks(range(4), setting_labels)
    ax.set_xlabel(xlabel)
    ax.axhline(1.5, color=".8", lw=.7, ls=":")
    ax.grid(axis="x", alpha=.15)
    ax.set_ylim(3.45, -.55)
axes[0].xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
axes[0].set_xlim(36, 72)
axes[0].legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(.5, 1.24))
axes[1].set_xlim(.7, 4)
save(fig, "art_planning_followup_v7", used)
(OUT / "plotted_data.json").write_text(json.dumps(evidence, indent=2) + "\n")
print("Validated and rendered three figures: 36 component contrasts, 12 validation contrasts, 16 planning estimates.")
