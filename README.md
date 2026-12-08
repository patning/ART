# Adaptive Residual Transport

Code accompanying **Adaptive Residual Transport for Counterfactual World Models**, Ning Ning. This release corresponds to `main_icwm2027_2.tex`, packaged on December 6, 2026.

The folder contains the numerical method, controlled simulators, neural fitting and evaluation, experiment settings, statistical analysis, plotting code, and compact published result summaries. Historical drafts, cluster launchers, logs, cached features, trained weights, and unrelated experiments are excluded. The separate `ART_arXiv` folder contains the manuscript and its figure assets.

## Overview and results

![ART overview: select disturbance geometry, calibrate the factual residual, and predict the counterfactual endpoint](docs/figures/ARTChart.png)

**Adaptive residual correction.** ART learns action-dependent disturbance geometry from factual data and calibrates the observed residual before transferring it to an alternative action. In the mechanism study, it reduces pooled physical normalized mean squared error (NMSE) by **56.9% under anisotropic rotation** and **34.2% under positive gain**, relative to matched after-readout CWM. Lower NMSE is better.

### Appearance sensitivity

![ART and CWM NMSE across ten paired seed blocks under persistent and changing appearance](docs/figures/appearance.png)

Small dots show all ten paired seed blocks; large dots show pooled NMSE. Under persistent appearance, ART reduces NMSE by **60.0% for rotation** and **50.8% for gain/rotation**, with all ten blocks favoring ART. Under independently changing appearance, the reductions shrink to **0.87% and 1.44%**. The panels use different vertical scales.

### Planning outcomes

![Paired ART and CWM planning success and regret across the four appearance settings](docs/figures/planning.png)

With the same sixteen joint-action candidates per goal, ART improves planning success by **13.5 and 12.1 percentage points** under persistent appearance, compared with **0.21 and 0.30 points** under changing appearance. Each setting pools 20,480 events across ten seed blocks. Success means reaching within 0.05 of the goal; higher success and lower regret are better. These are descriptive results from controlled planar experiments with supervised endpoint readouts.

## Quick start: CPU checks and published figures

Run these commands from this folder. Python 3.11 is recommended for the visual environment; the CPU checks and plotting were also verified on Python 3.9.13. No editable package installation is needed.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-core.txt
python -m unittest discover -s tests -v
python -m plotting.make_all
```

The last command verifies the saved summaries and generates 15 PDFs under `outputs/paper_figures/figures/`, plus previews and a hash manifest. These reproduce the numerical content of the manuscript's generated figures. The two introductory PNG illustrations are supplied with the manuscript. Plot appearance can vary with font and Matplotlib versions.

The data in `results/published/` are the completed study's summaries, including block-level estimates and saved intervals. Rendering them does **not** rerun training or bootstrap inference. `results/published/manifest.json` records the original and packaged checksums; only formatting and machine-specific execution paths were changed.

## Reproduce experiments

Visual fitting and inference require Linux with a CUDA-capable GPU and the additional dependencies below. The original model checks used an A100 with 40 GB of memory; this is a reference environment, not a measured minimum. Full runs retain substantial feature caches, checkpoints, and per-event arrays under `outputs/`. Use a clone on storage suitable for a complete experiment run.

```bash
python -m pip install -r requirements-visual.txt
python -m tests.gpu_models --out outputs/gpu_model_tests
python -m experiments.reproduce prepare
python -m experiments.reproduce mechanism --smoke --run
python -m experiments.reproduce appearance --smoke --run
python -m experiments.reproduce calibration --smoke --run
python -m experiments.reproduce stress --smoke --run
```

Smoke runs exercise reduced budgets in separate `outputs/*/smoke/` directories. They are technical checks and cannot stand in for paper estimates. The full sequence is:

```bash
python -m experiments.reproduce all                 # print the ordered commands
python -m experiments.reproduce all --run           # execute the full sequence
python -m experiments.export_results
python -m plotting.make_all --results outputs/exported_results
```

Each stage can also be printed or executed individually: `mechanism`, `appearance`, `calibration`, `stress`, or `ablations`. `--run` executes; otherwise the commands are only printed. `prepare` creates and verifies the new run protocols. See [docs/REPRODUCTION.md](docs/REPRODUCTION.md) for ordering, outputs, and resuming runs.

## Code map

| Location | Purpose |
| --- | --- |
| `art/transport.py` | ART candidate fitting, factual selection, guard, and residual maps |
| `art/baselines.py`, `art/matched.py`, `art/spectral.py` | Matched residual baselines and numerical geometry |
| `art/models.py`, `art/visual.py` | Shared predictor/readout, renderer, and pinned DINOv2 features |
| `art/statistics.py` | Paired hierarchical bootstrap and simultaneous intervals |
| `experiments/mechanism/` | Rotation, additive, gain, and spherical mechanism study |
| `experiments/appearance/` | Paired appearance study, calibration sensitivity, and stress study |
| `experiments/ablations.py` | Component and factual-data ablations |
| `plotting/` | Current manuscript figure renderers |
| `tests/` | CPU scientific checks and the separate CUDA model check |
| `results/published/` | Compact summaries for plotting without retraining |
| `third_party/` | Upstream source pins, licenses, and positional-encoding test reference |

The layout follows the useful separation of method code, experiment stages, configurations, and tests in the [official CWM repository](https://github.com/galilai-group/counterfactual-WM). This paper uses a **matched CWM adaptation**: its own renderer and 6,528-dimensional DINOv2 CLS-plus-pooled-patch features. It does not reproduce every benchmark in the CWM paper.

## Method interface

```python
import numpy as np
from art import fit_transport

# train and validation: (number_of_actions, events_per_action, 2)
# They contain factual physical residuals from independent fitting splits.
# B and N: (2, 2) shared-error and readout-noise covariance estimates.
model = fit_transport(grid, train, validation, B, N, bootstrap=100, L=2.0)
K = model.maps(source_action_indices, target_action_indices)["adaptive_transport"]
prediction = target_mean + np.einsum("...ij,...j->...i", K, observed - source_mean)
```

`grid` must contain at least six strictly increasing supported action levels. The fitter receives factual residuals and calibration estimates. Counterfactual targets and simulator states are confined to evaluation after the public maps are frozen. `model.diagnostics` records the selected candidate, factual scores, and guard diagnostics.

## Validation and provenance

[VERIFICATION.json](VERIFICATION.json) lists checks actually run on this portable package. CPU checks, figure rendering, and the small stress pipeline were exercised during packaging. The full neural studies and the CUDA model check were **not rerun**; GPU dependencies were not available on the packaging machine. Exact numerical agreement across GPU/library environments has not been established.

The scientific fitting code and experiment settings come from the current research tree. Paths, imports, orchestration, and run identities were adapted for this release. New runs bind to the release's own source/configuration hashes; they do not reuse the original cluster's checkpoint identities. [provenance.json](provenance.json) maps the retained code to its original sources, and [FILES.sha256](FILES.sha256) covers the release files.

Applicable upstream licenses are preserved in [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt). A license for the original ART code has not been selected. `CITATION.cff` contains manuscript metadata; add the arXiv identifier and repository URL when they exist.
