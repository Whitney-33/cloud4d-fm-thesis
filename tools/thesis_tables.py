"""Thesis tables: Cloud4D (LWP-conservation reproduction), VIP-CT, FM-R and its four ablations on the real test set.

python tools/thesis_tables.py            (from the repository root, inside the project environment)

Reads results/<model>/samples.tar.gz (one JSON per Cloudnet sample, written by the strict real evaluation),
re-uses the per-sample scoring of stage2_3dgs_fm_v2/scripts/real_compare.py and writes
results/thesis_tables.{json,md}: point values plus observation-day paired bootstrap differences
(12 days, 10,000 replicates, seed 6419; positive = FM-R better).
"""
import json
import sys
import tarfile
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import stage2_3dgs_fm_v2.scripts.real_compare as RC  # noqa: E402

MODELS = [('cloud4d_conserved', 'Cloud4D (LWP conservation)'), ('vipct', 'VIP-CT (0.15 g/m3 floor)'), ('fmr_pa', 'FM-R (ours)'),
          ('gparam_r', 'A1: no flow matching'), ('fmr_vox', 'A2: voxel field'), ('fmr_noprop', 'A3: no proposal head'),
          ('fmr_noroll', 'A4: no rollout supervision'),
          ('vipct_raw', 'VIP-CT without floor (supplementary)')]
MAIN = [('lwc_cloud_only_mae_g_m3', 'LWC MAE, cloudy bins (g/m3)', True), ('occ_f1', 'Occupancy F1', False),
        ('lwp_mae_kg_m2', 'LWP MAE, all samples (kg/m2)', True), ('cbh_mae_m', 'CBH MAE (m)', True),
        ('cth_mae_m', 'CTH MAE (m)', True)]
AUTHOR = [('author_lwc_tp_allbins_g_m3', 'Author-style LWC MAE (g/m3)', True),
          ('author_lwc_relative_pct', 'Author-style LWC relative error (%)', True),
          ('author_lwp_pred_cloudy_kg_m2', 'Author-style LWP MAE, predicted-cloudy (kg/m2)', True),
          ('author_lwp_obs_cloudy_kg_m2', 'Author-style LWP MAE, observed-cloudy (kg/m2)', True)]
HEIGHT = [('cbh_t001_mae_m', 'CBH MAE, 0.01 g/m3 boundary (m)', True),
          ('cth_t001_mae_m', 'CTH MAE, 0.01 g/m3 boundary (m)', True)]


def tables(ids, days):
    out = {}
    truth = None
    with tempfile.TemporaryDirectory() as tmp:
        for name, _ in MODELS:
            d = Path(tmp) / name
            with tarfile.open(ROOT / 'results' / name / 'samples.tar.gz') as tar:
                tar.extractall(d, filter='data')
            out[name], reference = RC.load(d / 'real_eval_strict', ids, days)
            if truth is None:
                truth = reference
            elif truth != reference:
                raise ValueError(f'{name}: Cloudnet reference mismatch')
    return out


def main():
    if RC.read(ROOT / 'results/vipct/config.json')['density_cutoff_g_m3'] != .15:
        raise ValueError('The primary VIP-CT archive must use 0.15 g/m³')
    ids = RC.read(RC.REFERENCE / 'sample_ids.json')
    days = sorted({s[:8] for s in ids})
    t = tables(ids, days)
    rng = np.random.default_rng(RC.SEED)
    draws = rng.integers(0, len(days), size=(RC.B, len(days)))
    w = np.stack([np.bincount(r, minlength=len(days)) for r in draws]).astype(float)
    groups = [(MAIN, RC.values), (AUTHOR, RC.author_values), (HEIGHT, RC.height_values)]
    point, paired = {}, {}
    for name, _ in MODELS:
        s = t[name].sum(0)
        point[name] = {k: float(v) for g, f in groups for (k, _, _), v in zip(g, f(s))}
        point[name].update(tp=int(s[2]), fp=int(s[3]), fn=int(s[4]), cbh_n=int(s[8]), cth_n=int(s[10]),
                           tp_valid_bins=int(s[12]), pred_cloudy_n=int(s[16]), obs_cloudy_n=int(s[18]),
                           cbh_t001_n=int(s[20]))
    for name, _ in MODELS:
        if name == 'fmr_pa':
            continue
        rows = {}
        for g, f in groups:
            a, b = f(w @ t['fmr_pa']), f(w @ t[name])
            for j, (k, _, lower) in enumerate(g):
                sign = -1. if lower else 1.
                d = sign * (a[:, j] - b[:, j])
                d = d[np.isfinite(d)]
                lo, hi = np.quantile(d, [.025, .975])
                rows[k] = dict(diff=sign * (point['fmr_pa'][k] - point[name][k]), ci95=[float(lo), float(hi)],
                               significant=bool(lo > 0 or hi < 0))
        paired[f'fmr_pa_vs_{name}'] = rows
    (ROOT / 'results' / 'thesis_tables.json').write_text(json.dumps(dict(
        samples=len(ids), days=len(days), bootstrap=dict(unit='observation day', replicates=RC.B, seed=RC.SEED),
        point=point, paired=paired), indent=1))
    fmt = lambda v: f'{v:.4g}'  # noqa: E731
    md = ['| Metric | ' + ' | '.join(l for _, l in MODELS) + ' |', '|---|' + '---:|' * len(MODELS)]
    for g, _ in groups:
        for k, label, _ in g:
            md.append(f'| {label} | ' + ' | '.join(fmt(point[n][k]) for n, _ in MODELS) + ' |')
    md.append('| TP / FP / FN | ' + ' | '.join(f"{point[n]['tp']} / {point[n]['fp']} / {point[n]['fn']}"
                                               for n, _ in MODELS) + ' |')
    for key, title in [('cbh_n', 'CBH samples'), ('cth_n', 'CTH samples'), ('pred_cloudy_n', 'Predicted-cloudy samples'),
                       ('tp_valid_bins', 'Valid bins in TP samples')]:
        md.append('| ' + title + ' | ' + ' | '.join(str(point[n][key]) for n, _ in MODELS) + ' |')
    md += ['', '[VIP-CT threshold sweep](vipct_sweep/README.md) · [All model metrics (CSV)](vipct_sweep/vipct_main.csv)',
           '', '| FM-R vs | ' + ' | '.join(l for g, _ in groups for _, l, _ in g) + ' |', '|---|' + '---|' * 11]
    for n, label in MODELS:
        if n == 'fmr_pa':
            continue
        r = paired[f'fmr_pa_vs_{n}']
        md.append(f'| {label} | ' + ' | '.join(
            f"{r[k]['diff']:+.3g} [{r[k]['ci95'][0]:+.3g}, {r[k]['ci95'][1]:+.3g}]{' *' if r[k]['significant'] else ''}"
            for g, _ in groups for k, _, _ in g) + ' |')
    (ROOT / 'results' / 'thesis_tables.md').write_text('\n'.join(md) + '\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
