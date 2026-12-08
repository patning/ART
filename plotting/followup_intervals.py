"""Regenerate the paired-interval and winding figures from packaged aggregate evidence."""
from pathlib import Path
import argparse
import json
import numpy as np
LABELS = {'adaptive_transport': 'ART', 'adaptive_no_guard': 'ART without guard', 'adaptive_full_geometry': 'Fixed full geometry', 'adaptive_no_calibration': 'ART without map calibration', 'cwm': 'CWM after readout', 'uncertainty_raw': 'Fixed-spectrum UCST', 'uncertainty_guarded': 'Guarded fixed-spectrum UCST', 'calibrated_scale': 'Calibrated scale', 'calibrated_identity_pooled': 'Calibrated identity, pooled', 'calibrated_identity_unpooled': 'Calibrated identity, unpooled', 'calibrated_known_command_pooled': 'Calibrated command, pooled', 'calibrated_known_command_unpooled': 'Calibrated command, unpooled', 'calibrated_spectral_unpooled': 'Calibrated spectral, unpooled', 'calibrated_ot_pooled': 'Calibrated OT, pooled', 'calibrated_ot_unpooled': 'Calibrated OT, unpooled', 'trace_spectral_pooled': 'Trace spectral, pooled', 'cwm_feature_readout': 'Feature CWM then readout', 'mean': 'Mean only', 'copy': 'Copy factual endpoint', 'trace_spectral_unpooled': 'Trace spectral, unpooled', 'known_command': 'Public-command rotation, uncalibrated', 'spectral_raw': 'Raw spectral transport', 'corrected_spectral': 'Corrected spectral transport', 'noise_only': 'Readout-noise weighting only', 'shared_only': 'Shared-error weighting only', 'unsynchronized': 'Unsynchronized spectral transport', 'wc': 'Whitening-coloring', 'ot': 'Gaussian optimal transport', 'reference': 'Fixed-reference transport', 'scale': 'Trace-ratio scaling', 'calibrated_wc_pooled': 'Calibrated whitening-coloring, pooled', 'calibrated_wc_unpooled': 'Calibrated whitening-coloring, unpooled', 'calibrated_reference_pooled': 'Calibrated fixed-reference, pooled', 'calibrated_reference_unpooled': 'Calibrated fixed-reference, unpooled'}
SETTINGS = {'rotating': 'Rotation, persistent', 'combined': 'Gain + rotation, persistent', 'rotating_appearance': 'Rotation, changing', 'combined_appearance': 'Gain + rotation, changing'}
REGIMES = {'rotating': 'Anisotropic rotation', 'additive': 'Additive disturbance', 'gain': 'Positive gain', 'isotropic': 'Spherical hidden rotation'}
MODE_LABELS = {'fixed_geometry': 'W', 'recomputed_gamma_refit': 'R', 'fixed_gamma_refit': 'F'}
def label(name):
    return LABELS.get(name, name.replace('_', ' '))

def figures(visual, calibration, stress, plan, paper, smoke=False):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    destination = paper / 'figures'; destination.mkdir(exist_ok=True)
    colors = {'adaptive_transport': '#16689b', 'cwm': '#b64b36', 'uncertainty_raw': '#8b7625', 'adaptive_no_guard': '#6b5698'}
    methods = ('adaptive_transport', 'cwm')
    fig, axes = plt.subplots(2, 2, figsize=(9, 4.5))
    for ax, regime in zip(axes.flat, SETTINGS):
        record = next(r for r in visual['analyses'] if r['regime'] == regime and r['condition'] == 'q_only')
        family = record['families_by_rng'][str(7 if smoke else plan['statistics']['primary_rng_seeds'][0])]['strong_matched']['comparisons']
        for index, method in enumerate(plan['strong_matched']):
            metric = family[method]['metrics']['nmse']; interval = metric['simultaneous_CI95']['interval']
            if interval is not None:
                ax.hlines(index, *interval, color='#16689b')
            ax.plot(metric['estimate'], index, 'o', color='#16689b', ms=3)
        ax.set_yticks(range(len(plan['strong_matched'])), [label(m) for m in plan['strong_matched']], fontsize=7)
        ax.invert_yaxis(); ax.axvline(0, color='.4', lw=.8); ax.set_title(SETTINGS[regime], fontsize=10)
        ax.set_xlabel('CWM NMSE minus ART NMSE', fontsize=8); ax.grid(axis='x', alpha=.2)
    if smoke:
        fig.suptitle('EXECUTION VALIDATION ONLY', fontsize=12)
    fig.tight_layout(); fig.savefig(destination / 'visual_intervals_v7.pdf', metadata={'CreationDate': None, 'ModDate': None}); plt.close(fig)

    def response(ax, rows, xkey, selected=methods):
        rows = sorted(rows, key=lambda r: r['case'][xkey])
        if not rows:
            ax.text(.5, .5, 'No smoke fixture', transform=ax.transAxes, ha='center', va='center', fontsize=8)
            return
        for method in selected:
            ax.errorbar([r['case'][xkey] for r in rows], [r['metrics'][method]['nmse_mean'] for r in rows],
                        yerr=None if smoke else [r['metrics'][method]['nmse_seed_sd'] for r in rows],
                        marker='o', ms=3, lw=1, capsize=2, color=colors[method], label=label(method))
        ax.grid(alpha=.2); ax.tick_params(labelsize=8)

    fig, axes = plt.subplots(2, 2, figsize=(9, 6), squeeze=False)
    for i, delta in enumerate((.1, .5)):
        for j, L in enumerate((13., 2.)):
            ax = axes[i, j]
            rows = [r for r in stress['cells'] if r['case']['angle_law'] == 'winding' and r['case']['delta'] == delta and r['case']['declared_L'] == L]
            response(ax, rows, 'G', ('adaptive_transport', 'adaptive_no_guard', 'cwm'))
            ax.set_xticks([9, 17, 33, 65]); ax.set_xlabel('Supported actions'); ax.set_ylabel('NMSE')
            ax.set_title(f'delta={delta:g}; L={L:g} ' + ('(valid)' if L == 13 else '(misspecified)'), fontsize=10)
    axes[0, 0].legend(fontsize=7); fig.tight_layout(); fig.savefig(destination / 'stress_winding_v7.pdf', metadata={'CreationDate': None, 'ModDate': None}); plt.close(fig)
