"""Compare finished strict real evaluations (PROTOCOL 6.z): 5 target metrics, observation-day paired bootstrap.

python -m stage2_3dgs_fm_v2.scripts.real_compare
Methods: conserved model (target to beat), revision3 (reference), every v2 arm with a complete
runs/final/<name>/real_eval_strict. Writes runs/final/comparison.{json,md}.
"""
import json
import math
from pathlib import Path

import numpy as np

import stage2_3dgs_fm_v2  # noqa: F401
from stage2_3dgs_fm_v2 import RUNS
from stage2_3dgs.paths import BASELINE, REFERENCE, RUNS as OLD_RUNS

B, SEED = 10000, 6419
METRICS = [  # key in metrics.json, label, lower-is-better
    ('lwc_cloud_only_mae_g_m3', '有云高度 LWC MAE (g/m³)', True),
    ('occ_f1', '柱占据 F1', False),
    ('lwp_mae_kg_m2', 'LWP MAE (kg/m²)', True),
    ('cbh_mae_m', 'CBH MAE (m)', True),
    ('cth_mae_m', 'CTH MAE (m)', True),
]
# Author-style definitions (descriptive; inferred from arXiv 2511.19431 Table 1 / footnote 3, not stated there):
#   LWC: MAE over ALL valid radar height bins of samples where both radar and prediction are cloudy (TP samples);
#        relative error = that MAE / mean radar LWC of the cloudy (> 0) bins of the same samples.
#   LWP: MAE over predicted-cloudy samples (alternative: radar-cloudy samples).
# The sample sets depend on each model's occupancy, so these columns are not paired comparisons.
AUTHOR = [
    ('author_lwc_tp_allbins_g_m3', '作者口径 LWC MAE（TP 样本全部高度格，g/m³）', True),
    ('author_lwc_relative_pct', '作者口径 LWC 相对误差（%）', True),
    ('author_lwp_pred_cloudy_kg_m2', '作者口径 LWP MAE（预测有云样本，kg/m²）', True),
    ('author_lwp_obs_cloudy_kg_m2', '作者口径 LWP MAE（观测有云样本，kg/m²）', True),
]
# per-day sums: lwc_err lwc_n tp fp fn lwp_err lwp_n cbh_err cbh_n cth_err cth_n | author: tp_err tp_n tp_gt tp_gt_n
#               lwp_pc_err lwp_pc_n lwp_oc_err lwp_oc_n | 6.z.4: cbh_t_err cbh_t_n cth_t_err cth_t_n
K = 23
# PROTOCOL 6.z.4 supplementary heights: a bin is cloudy if LWC >= T_CLOUD (g/m3), same rule for the Cloudnet profile
# and the 25 m model column; CBH / CTH = lowest / highest cloudy bin centre; scored when both have one.
T_CLOUD = 0.01
MODEL_H = (np.arange(160) + .5) * 25.
HEIGHT_T = [('cbh_t001_mae_m', 'CBH MAE（≥0.01 g/m³，同口径）(m)', True), ('cth_t001_mae_m', 'CTH MAE（≥0.01 g/m³，同口径）(m)', True)]
NAMES = {'conserved': 'Cloud4D', 'revision3': 'revision3（参考）', 'fmr_pa': 'FM-R', 'gphys_pa': 'G-phys', 'gparam_r': 'G-param-R（无流消融）',
         'gparam_pa': 'G-param', 'gvox_pa': 'G-vox（体素消融）', 'fmr_vox': 'FM-R-vox（A2 体素消融）',
         'fmr_noprop': 'FM-R-noprop（A3 无 proposal）', 'fmr_noroll': 'FM-R-noroll（A4 无 rollout）'}


def read(path):
    return json.loads(Path(path).read_text())


def finite(x):
    return x is not None and math.isfinite(x)


def sample_row(s):
    r = np.zeros(K)
    for ref, est in zip(s['lwc_cloudnet_g_m3'], s['lwc_prediction_g_m3']):
        if finite(ref) and ref > 0:
            r[0] += abs(est - ref)
            r[1] += 1
    gt, p = s['cloudnet'], s['prediction']
    if gt['occ'] in (0, 1):
        r[2] += gt['occ'] == 1 and p['occ'] == 1
        r[3] += gt['occ'] == 0 and p['occ'] == 1
        r[4] += gt['occ'] == 1 and p['occ'] == 0
    for j, key in ((5, 'lwp_kg_m2'), (7, 'cbh_m_agl'), (9, 'cth_m_agl')):
        if finite(gt[key]) and finite(p[key]):
            r[j] += abs(p[key] - gt[key])
            r[j + 1] += 1
    if gt['occ'] == 1 and p['occ'] == 1:
        for ref, est in zip(s['lwc_cloudnet_g_m3'], s['lwc_prediction_g_m3']):
            if finite(ref):
                r[11] += abs(est - ref)
                r[12] += 1
                if ref > 0:
                    r[13] += ref
                    r[14] += 1
    ob = [h for h, v in zip(s['height_m_agl'], s['lwc_cloudnet_g_m3']) if finite(v) and v >= T_CLOUD]
    pb = [h for h, v in zip(MODEL_H, s['model_lwc_g_m3']) if v >= T_CLOUD]
    if ob and pb:
        r[19] += abs(pb[0] - ob[0])
        r[20] += 1
        r[21] += abs(pb[-1] - ob[-1])
        r[22] += 1
    if finite(gt['lwp_kg_m2']) and finite(p['lwp_kg_m2']):
        err = abs(p['lwp_kg_m2'] - gt['lwp_kg_m2'])
        if p['occ'] == 1:
            r[15] += err
            r[16] += 1
        if gt['occ'] == 1:
            r[17] += err
            r[18] += 1
    return r


def author_values(t):
    with np.errstate(invalid='ignore', divide='ignore'):
        mae = t[..., 11] / t[..., 12]
        return np.stack((mae, 100 * mae / (t[..., 13] / t[..., 14]), t[..., 15] / t[..., 16], t[..., 17] / t[..., 18]), -1)


def height_values(t):
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.stack((t[..., 19] / t[..., 20], t[..., 21] / t[..., 22]), -1)


def values(t):
    """t (..., K) summed table -> (..., 5) metrics in METRICS order."""
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.stack((t[..., 0] / t[..., 1], 2 * t[..., 2] / (2 * t[..., 2] + t[..., 3] + t[..., 4]),
                         t[..., 5] / t[..., 6], t[..., 7] / t[..., 8], t[..., 9] / t[..., 10]), -1)


def load(directory, ids, days):
    table = np.zeros((len(days), K))
    di = {d: i for i, d in enumerate(days)}
    truth = {}
    for sid in ids:
        s = read(directory / 'samples' / f'{sid}.json')
        table[di[sid[:8]]] += sample_row(s)
        truth[sid] = (s['cloudnet'], s['height_m_agl'], s['lwc_cloudnet_g_m3'])
    return table, truth


def main():
    from stage2_3dgs_fm_v2.scripts.train import write
    ids = read(REFERENCE / 'sample_ids.json')
    assert len(ids) == len(set(ids)) == 1598
    days = sorted({sid[:8] for sid in ids})
    methods = {'conserved': BASELINE / 'real_eval_strict', 'revision3': OLD_RUNS / 'revision3/final/real_eval_strict'}
    for name in ('fmr_pa', 'gphys_pa', 'gparam_r', 'gparam_pa', 'gvox_pa', 'fmr_vox', 'fmr_noprop', 'fmr_noroll'):
        d = RUNS / 'final' / name / 'real_eval_strict'
        if (d / 'metrics.json').exists() and read(d / 'metrics.json')['complete']:
            methods[name] = d
    ref_cfg = read(methods['conserved'] / 'config.json')
    tables, reported, truth0 = {}, {}, None
    for name, d in methods.items():
        cfg = read(d / 'config.json')
        for k in ('sample_ids', 'qc', 'threshold', 'real_world', 'testset', 'stage1'):
            if cfg[k] != ref_cfg[k]:
                raise RuntimeError(f'{name}: evaluation config differs in {k}')
        tables[name], truth = load(d, ids, days)
        if truth0 is None:
            truth0 = truth
        elif truth != truth0:
            raise RuntimeError(f'{name}: reference observations differ')
        m = read(d / 'metrics.json')
        reported[name] = m
        mine = values(tables[name].sum(0))
        for j, (key, _, _) in enumerate(METRICS):
            if not math.isclose(mine[j], m[key], rel_tol=1e-9, abs_tol=1e-12):
                raise RuntimeError(f'{name}: recomputed {key} {mine[j]} != {m[key]}')
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, len(days), size=(B, len(days)))
    weights = np.stack([np.bincount(r, minlength=len(days)) for r in draws]).astype(float)
    boot = {n: values(weights @ t) for n, t in tables.items()}          # (B, 5)
    point = {n: values(t.sum(0)) for n, t in tables.items()}
    a_point = {n: author_values(t.sum(0)) for n, t in tables.items()}
    a_boot = {n: author_values(weights @ t) for n, t in tables.items()}
    a_counts = {n: dict(tp_samples=int(t[:, 2].sum()), tp_bins=int(t[:, 12].sum()), tp_cloudy_bins=int(t[:, 14].sum()),
                        pred_cloudy_lwp_samples=int(t[:, 16].sum()), obs_cloudy_lwp_samples=int(t[:, 18].sum()))
                for n, t in tables.items()}
    h_point = {n: height_values(t.sum(0)) for n, t in tables.items()}
    h_boot = {n: height_values(weights @ t) for n, t in tables.items()}
    h_counts = {n: dict(cbh_n=int(t[:, 20].sum()), cth_n=int(t[:, 22].sum())) for n, t in tables.items()}
    a_comp = {}
    for a in [n for n in methods if n != 'conserved']:
        rows = {}
        for j, (key, _, lower) in enumerate(AUTHOR):
            sign = -1. if lower else 1.
            diff = sign * (a_boot[a][:, j] - a_boot['conserved'][:, j])
            diff = diff[np.isfinite(diff)]
            lo, hi = np.quantile(diff, [.025, .975])
            rows[key] = dict(a=float(a_point[a][j]), conserved=float(a_point['conserved'][j]),
                             improvement=float(sign * (a_point[a][j] - a_point['conserved'][j])), ci95=[float(lo), float(hi)])
        a_comp[f'{a}_vs_conserved'] = rows
    v2 = [n for n in methods if n not in ('conserved', 'revision3')]
    pairs = [(a, 'conserved') for a in v2 + ['revision3']] + [(a, 'revision3') for a in v2]
    pairs += [(a, b) for i, a in enumerate(v2) for b in v2[i + 1:]]
    comparisons = {}
    for a, b in pairs:
        rows = {}
        for j, (key, label, lower) in enumerate(METRICS):
            sign = -1. if lower else 1.                 # improvement of a over b, positive = a better
            diff = sign * (boot[a][:, j] - boot[b][:, j])
            diff = diff[np.isfinite(diff)]
            lo, hi = np.quantile(diff, [.025, .975])
            rows[key] = dict(a=float(point[a][j]), b=float(point[b][j]),
                             improvement=float(sign * (point[a][j] - point[b][j])),
                             ci95=[float(lo), float(hi)], p_a_not_better=float(np.mean(diff <= 0)),
                             significant=bool(lo > 0), better=bool(sign * (point[a][j] - point[b][j]) > 0))
        comparisons[f'{a}_vs_{b}'] = rows
    h_comp = {}
    for a, b in pairs:
        rows = {}
        for j, (key, _, _) in enumerate(HEIGHT_T):
            diff = -(h_boot[a][:, j] - h_boot[b][:, j])
            diff = diff[np.isfinite(diff)]
            lo, hi = np.quantile(diff, [.025, .975])
            rows[key] = dict(a=float(h_point[a][j]), b=float(h_point[b][j]), improvement=float(h_point[b][j] - h_point[a][j]),
                             ci95=[float(lo), float(hi)], significant=bool(lo > 0))
        h_comp[f'{a}_vs_{b}'] = rows
    targets = {}
    for n in v2:
        c = comparisons[f'{n}_vs_conserved']
        targets[n] = dict(all_five_better=all(r['better'] for r in c.values()),
                          all_five_significant=all(r['significant'] for r in c.values()),
                          lwc_below_021=bool(point[n][0] < .21),
                          per_metric={k: r['better'] for k, r in c.items()})
    extra = {n: dict(mean_active_k=float(np.mean([read(d / 'samples' / f'{s}.json')['gaussian_active_k'] for s in ids])),
                     mean_forward_seconds=float(np.mean([read(d / 'samples' / f'{s}.json')['forward_seconds'] for s in ids[1:]])),
                     lock={k: read(RUNS / 'final' / n / 'locked.json')[k]
                           for k in ('step', 'variant', 'cutoff_g_m3', 'weight_sha256')})
             for n, d in methods.items() if n in v2}
    result = dict(methods={n: str(d) for n, d in methods.items()}, samples=len(ids), days=len(days),
                  bootstrap=dict(replicates=B, seed=SEED, unit='UTC observation day (all samples of a day together)'),
                  point={n: dict(zip([k for k, _, _ in METRICS], map(float, p))) for n, p in point.items()},
                  comparisons=comparisons, targets=targets, v2=extra,
                  author_style=dict(definition='inferred from arXiv 2511.19431 Table 1 / footnote 3; descriptive, '
                                               'model-dependent sample sets (not paired)',
                                    point={n: dict(zip([k for k, _, _ in AUTHOR], map(float, p))) for n, p in a_point.items()},
                                    counts=a_counts, vs_conserved=a_comp,
                                    paper=dict(lwc_g_m3=0.029, lwc_relative_pct=8.9, lwp_kg_m2=0.063, occ_f1=0.70,
                                               cbh_m=189.58, cth_m=295.77)),
                  height_t001=dict(definition='PROTOCOL 6.z.4: bin cloudy if LWC >= 0.01 g/m3 for observation and '
                                              'prediction; CBH/CTH = lowest/highest cloudy bin centre; supplementary',
                                   point={n: dict(zip([k for k, _, _ in HEIGHT_T], map(float, p))) for n, p in h_point.items()},
                                   counts=h_counts, comparisons=h_comp),
                  counts={n: {k: reported[n][k] for k in ('lwc_cloud_only_n_bins', 'cbh_n_samples', 'cth_n_samples',
                                                          'occ_counts')} for n in methods})
    write(RUNS / 'final' / 'comparison.json', result)
    lines = ['# FM v2 真实测试集（real_eval_strict）最终对比', '',
             f'1,598 个样本、{len(days)} 个观测日、6,824 个有云高度格；模型、后处理与阈值仅按 LES 锁定，每组只评测一次。', '',
             '| 指标 | ' + ' | '.join(NAMES.get(n, n) for n in methods) + ' |',
             '|---|' + '---:|' * len(methods)]
    for j, (key, label, _) in enumerate(METRICS):
        lines.append(f'| {label} | ' + ' | '.join(f'{point[n][j]:.5g}' for n in methods) + ' |')
    lines += ['', '## 配对差值（正数 = 前者更好），观测日配对 bootstrap 95% 区间', '',
              '| 对比 | ' + ' | '.join(label for _, label, _ in METRICS) + ' |', '|---|' + '---|' * len(METRICS)]
    for pair, rows in comparisons.items():
        a, b = pair.split('_vs_')
        cells = [f"{r['improvement']:+.4g} [{r['ci95'][0]:+.3g}, {r['ci95'][1]:+.3g}]{' *' if r['significant'] else ''}"
                 for r in rows.values()]
        lines.append(f'| {NAMES.get(a, a)} vs {NAMES.get(b, b)} | ' + ' | '.join(cells) + ' |')
    lines += ['', '`*` = 95% 区间不含 0。', '',
              '## 作者口径（推断自论文 Table 1 / 脚注 3，仅作描述）', '',
              'LWC：雷达与预测都有云的样本（TP）中全部有效高度格的 MAE；相对误差 = 该 MAE / 同批样本雷达有云格 LWC 均值。'
              'LWP：预测有云样本（及观测有云样本）的 MAE。各模型的 TP / 预测有云样本集合不同，不是配对比较。', '',
              '| 指标 | 论文 Cloud4D | ' + ' | '.join(NAMES.get(n, n) for n in methods) + ' |',
              '|---|---:|' + '---:|' * len(methods)]
    paper = ['0.029', '8.9', '0.063', '—']
    for j, (key, label, _) in enumerate(AUTHOR):
        lines.append(f'| {label} | {paper[j]} | ' + ' | '.join(f'{a_point[n][j]:.4g}' for n in methods) + ' |')
    lines.append('| TP 样本数 / 预测有云样本数 | — | ' + ' | '.join(
        f"{a_counts[n]['tp_samples']} / {a_counts[n]['pred_cloudy_lwp_samples']}" for n in methods) + ' |')
    lines += ['', '相对 Cloud4D（正数 = 更好；日 bootstrap 95% 区间，样本集合随模型变化，仅供参考）：', '',
              '| 模型 | ' + ' | '.join(label for _, label, _ in AUTHOR) + ' |', '|---|' + '---|' * len(AUTHOR)]
    for pair, rows in a_comp.items():
        a = pair.split('_vs_')[0]
        lines.append(f'| {NAMES.get(a, a)} | ' + ' | '.join(
            f"{r['improvement']:+.4g} [{r['ci95'][0]:+.3g}, {r['ci95'][1]:+.3g}]" for r in rows.values()) + ' |')
    lines += ['', '## 补充口径：云边界阈值 0.01 g/m³ 的 CBH / CTH（PROTOCOL 6.z.4）', '',
              '观测（Cloudnet 剖面）与预测用同一规则：LWC ≥ 0.01 g/m³ 的格才算云；CBH / CTH = 最低 / 最高云格中心；'
              '两者都有云格的样本才计分。主结果仍是上面阈值 0 的 5 项。', '',
              '| 指标 | ' + ' | '.join(NAMES.get(n, n) for n in methods) + ' |', '|---|' + '---:|' * len(methods)]
    for j, (key, label, _) in enumerate(HEIGHT_T):
        lines.append(f'| {label} | ' + ' | '.join(f'{h_point[n][j]:.1f}' for n in methods) + ' |')
    lines.append('| 计分样本数 | ' + ' | '.join(str(h_counts[n]['cbh_n']) for n in methods) + ' |')
    lines += ['', '| 对比 | ' + ' | '.join(label for _, label, _ in HEIGHT_T) + ' |', '|---|---|---|']
    for pair, rows in h_comp.items():
        a, b = pair.split('_vs_')
        lines.append(f'| {NAMES.get(a, a)} vs {NAMES.get(b, b)} | ' + ' | '.join(
            f"{r['improvement']:+.4g} [{r['ci95'][0]:+.3g}, {r['ci95'][1]:+.3g}]{' *' if r['significant'] else ''}"
            for r in rows.values()) + ' |')
    lines += ['', '## 是否 5 项全部优于 Cloud4D（协议口径）', '']
    for n, t in targets.items():
        lines.append(f"- {NAMES.get(n, n)}：点估计 5 项全优 {t['all_five_better']}，5 项全部显著 {t['all_five_significant']}，"
                     f"LWC < 0.21 {t['lwc_below_021']}；逐项 {t['per_metric']}")
    (RUNS / 'final' / 'comparison.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
