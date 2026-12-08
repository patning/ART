"""Current covariance schematic, selection and fallback diagnostics."""
from .paths import OUTPUT
from pathlib import Path

import argparse

import hashlib

import json

import numpy as np

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from matplotlib.lines import Line2D

from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

BLUE, RED, GOLD, PURPLE, GRAY = "#16689b", "#b64b36", "#9b791d", "#786099", "#697782"

SETTINGS = ("rotating", "combined", "rotating_appearance", "combined_appearance")

SETTING_LABELS = ("Rotation / persistent", "Gain + rotation / persistent",
                  "Rotation / changing", "Gain + rotation / changing")

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 9,
    "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": .7, "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.facecolor": "white",
})

def save(fig, name, output):
    fig.savefig(output / "figures" / (name + ".pdf"),
                metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(output / "figure_previews" / (name + ".png"), dpi=190)
    plt.close(fig)

def covariance_geometry(output):
    fig, axes = plt.subplots(1, 4, figsize=(6.5, 2.1))
    phase = np.linspace(0, 2 * np.pi, 400)
    contour = np.diag(np.sqrt([1.5, .5])) @ np.array([np.cos(phase), np.sin(phase)])
    source = np.array([.8, .3])
    cases = [("Constant", 1., 0.), ("Gain", 1.4, 0.),
             ("Rotation", 1., np.deg2rad(55)), ("Gain + rotation", 1.4, np.deg2rad(55))]
    for ax, (title, gain, angle) in zip(axes, cases):
        rotation = np.array([[np.cos(angle), -np.sin(angle)],
                             [np.sin(angle), np.cos(angle)]])
        transform = gain * rotation
        target = transform @ contour
        point = transform @ source
        ax.plot(*contour, color=GRAY, lw=1.1, ls="--")
        ax.plot(*target, color=BLUE, lw=1.3)
        ax.fill(*target, color=BLUE, alpha=.06)
        ax.axhline(0, color=".8", lw=.5); ax.axvline(0, color=".8", lw=.5)
        ax.plot(*source, marker="o", ms=5, mec=GRAY, mfc="white", zorder=4)
        ax.annotate("", xy=point, xytext=(0, 0),
                    arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.5))
        ax.plot(*point, marker="D", color=BLUE, ms=3.5, zorder=5)
        ax.set(xlim=(-2, 2), ylim=(-2, 2), aspect="equal", xticks=[], yticks=[])
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(title, fontsize=9, weight="bold", pad=3)
        ax.set_xlabel("gain " + f"{gain:g}" + "; angle " + f"{np.rad2deg(angle):.0f}°",
                      fontsize=8, labelpad=3)
    handles = [
        Line2D([], [], color=GRAY, ls="--", lw=1.2, label="Factual covariance"),
        Line2D([], [], color=BLUE, lw=1.4, label="Alternative covariance"),
        Line2D([], [], color=GRAY, marker="o", mfc="white", ls="", label="Source disturbance"),
        Line2D([], [], color=BLUE, marker="D", ms=4, ls="", label="Transported disturbance"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False,
               bbox_to_anchor=(.5, .005), columnspacing=2.2)
    fig.subplots_adjust(left=.02, right=.98, top=.88, bottom=.29, wspace=.15)
    save(fig, "art_covariance_geometry", output)
    return {"factual_covariance": [[1.5, 0], [0, .5]], "source_disturbance": source.tolist(),
            "gain_ratios": [c[1] for c in cases],
            "rotation_degrees": [float(np.rad2deg(c[2])) for c in cases],
            "population_prediction_error_and_readout_covariances": "B=N=0",
            "interpretation": "Analytic illustration only; not fitted or benchmark data."}

def selection(data, output):
    branches = ("identity", "gain", "rotation", "gain_rotation")
    labels = ("Constant covariance", "Gain", "Rotation", "Gain + rotation")
    colors = (GRAY, GOLD, BLUE, PURPLE)
    counts = np.array([[data["selection"][reg].get(b, 0) for b in branches] for reg in SETTINGS])
    assert np.all(counts.sum(axis=1) == 10)
    fig, ax = plt.subplots(figsize=(6.5, 2.6))
    offset = np.zeros(4)
    for j, (label, color) in enumerate(zip(labels, colors)):
        ax.barh(np.arange(4), counts[:, j], left=offset, color=color,
                height=.58, label=label, edgecolor="white", lw=.7)
        for i in range(4):
            if counts[i, j]:
                ax.text(offset[i] + counts[i, j] / 2, i, str(counts[i, j]),
                        ha="center", va="center", color="white", weight="bold", fontsize=9)
        offset += counts[:, j]
    ax.set_yticks(range(4), SETTING_LABELS); ax.invert_yaxis()
    ax.set(xlim=(0, 10), xticks=range(0, 11, 2),
           xlabel="Fitted seed blocks (10 per setting)")
    ax.axhline(1.5, color=".75", lw=.7, ls=":")
    ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
    ax.legend(loc="upper center", bbox_to_anchor=(.42, 1.4), ncol=2,
              frameon=False, columnspacing=2, handlelength=1.4)
    fig.subplots_adjust(left=.30, right=.98, top=.68, bottom=.19)
    save(fig, "art_selection_branches", output)
    return dict(zip(SETTINGS, counts.tolist()))

def fallback(data, primary, output):
    cells = data["stress"]["cells"]
    assert len(cells) == 80
    delta = np.array([c["guard"]["paired_no_guard_minus_guard_nmse"] for c in cells])
    counts = {"lower_error": int(np.sum(delta > 1e-12)),
              "higher_error": int(np.sum(delta < -1e-12)),
              "unchanged": int(np.sum(np.abs(delta) <= 1e-12))}
    assert counts == {"lower_error": 1, "higher_error": 20, "unchanged": 59}
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.05),
                             gridspec_kw={"width_ratios": [1, 1.1]})
    ax = axes[0]
    ax.plot([0, 2.4], [0, 2.4], color=".55", lw=.8, ls="--", zorder=0)
    for law, color, marker, label in [("ordinary", BLUE, "o", "Ordinary angle law"),
                                    ("winding", RED, "^", "High-winding law")]:
        rows = [c for c in cells if c["case"]["angle_law"] == law]
        x = [c["metrics"]["adaptive_no_guard"]["nmse_mean"] for c in rows]
        y = [c["metrics"]["adaptive_transport"]["nmse_mean"] for c in rows]
        assert np.allclose(np.array(x) - np.array(y),
                           [c["guard"]["paired_no_guard_minus_guard_nmse"] for c in rows],
                           atol=1e-12, rtol=1e-10)
        ax.scatter(x, y, color=color, marker=marker, s=22, alpha=.7, lw=.5,
                   edgecolors="white", label=label)
    ax.set(xlim=(0, 2.4), ylim=(0, 2.4), aspect="equal",
           xlabel="Without fallback: mean NMSE", ylabel="With fallback: mean NMSE")
    ax.set_title("(a) 80 residual-level stress cells", loc="left", weight="bold", fontsize=9)
    ax.text(.07, 1.61, "Above line:\nfallback hurts", fontsize=8, color=RED)
    ax.grid(alpha=.14, lw=.6); ax.legend(loc="lower right", fontsize=7, frameon=False)
    ax = axes[1]
    vd = np.array([primary[r]["adaptive_no_guard"] - primary[r]["adaptive_transport"]
                   for r in SETTINGS])
    for i, value in enumerate(vd):
        color = BLUE if value > 1e-12 else RED if value < -1e-12 else GRAY
        ax.plot([0, value], [i, i], color=color, lw=2.3)
        ax.plot(value, i, "o", color=color, ms=5)
        ax.text(value + .018, i, f"{value:+.4f}" if abs(value) > 1e-12 else "0",
                va="center", fontsize=7.8,
                bbox=dict(facecolor="white", edgecolor="none", pad=.3))
    ax.set_yticks(range(4), ["Rotation\npersistent", "Gain + rotation\npersistent",
                            "Rotation\nchanging", "Gain + rotation\nchanging"])
    ax.set(ylim=(3.55, -.55), xlim=(-.11, .66), xlabel="No-guard NMSE − ART NMSE")
    ax.set_xticks([0, .2, .4, .6]); ax.axvline(0, color=".6", lw=.8)
    ax.set_title("(b) Fresh visual ablation", loc="left", weight="bold", fontsize=9, pad=12)
    ax.text(.96, .035, "Positive: fallback helps", transform=ax.transAxes,
            ha="right", fontsize=7.7, color=BLUE)
    ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", alpha=.14, lw=.6)
    fig.subplots_adjust(left=.09, right=.985, top=.86, bottom=.18, wspace=.68)
    save(fig, "art_fallback_tradeoff", output)
    return {"stress_unique_cells": 80, "stress_seeds_per_cell": 5,
            "stress_effect_counts": counts,
            "visual_no_guard_minus_art_nmse": dict(zip(SETTINGS, vd.tolist())),
            "stress_coordinates": [
                {"case_id": c["case"]["case_id"], "angle_law": c["case"]["angle_law"],
                 "no_guard": c["metrics"]["adaptive_no_guard"]["nmse_mean"],
                 "guard": c["metrics"]["adaptive_transport"]["nmse_mean"]} for c in cells],
            "coordinate_jitter": False}
