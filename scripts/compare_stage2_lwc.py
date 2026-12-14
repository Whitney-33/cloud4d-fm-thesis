"""Write the paired legacy/conserved Stage 2 cloud-only LWC comparison."""
import argparse
import json
from math import isclose
from pathlib import Path


def read(directory, filename):
    return json.loads((directory / filename).read_text())


def require_matching(old, new, fields):
    for field in fields:
        if new[field] != old[field]:
            raise ValueError(f'Evaluation comparison field differs: {field}')


def compare(baseline, run):
    old_les = read(baseline / 'les_validation_lwc_stages', 'metrics.json')
    new_les = read(run / 'les_validation_lwc_stages', 'metrics.json')
    require_matching(old_les, new_les, (
        'dataset', 'split', 'samples', 'available_samples', 'complete',
        'all_voxels', 'cloudy_voxels', 'cloud_only_definition', 'stage1_checkpoint',
    ))
    if new_les['samples'] != 153 or not new_les['complete'] or not new_les['stage2_lwp_conservation']:
        raise ValueError('Expected a complete 153-scene LWP-conserving LES evaluation')
    for key, value in old_les['stage1'].items():
        if not isclose(new_les['stage1'][key], value, rel_tol=1e-4):
            raise ValueError(f'Frozen Stage 1 baseline did not match for {key}')

    old_real_dir = baseline / 'real_eval_strict'
    new_real_dir = run / 'real_eval_strict'
    old_real_config = read(old_real_dir, 'config.json')
    new_real_config = read(new_real_dir, 'config.json')
    require_matching(old_real_config, new_real_config, (
        'real_world', 'testset', 'stage1', 'qc', 'threshold', 'sample_ids',
    ))
    old_real = read(old_real_dir, 'metrics.json')
    new_real = read(new_real_dir, 'metrics.json')
    require_matching(old_real, new_real, (
        'samples', 'complete', 'qc', 'lwc_cloud_only_n_samples', 'lwc_cloud_only_n_bins',
    ))
    if new_real['samples'] != 1598 or not new_real['complete'] or not new_real_config['stage2_lwp_conservation']:
        raise ValueError('Expected a complete 1,598-window LWP-conserving real evaluation')

    field_les = 'cloud_only_mae_g_m3'
    field_real = 'lwc_cloud_only_mae_g_m3'
    results = {
        'les': dict(samples=new_les['samples'], reference_positive_cells=new_les['cloudy_voxels'],
                    legacy_stage2_mae=old_les['stage2'][field_les], conserved_stage2_mae=new_les['stage2'][field_les],
                    frozen_stage1_mae=new_les['stage1'][field_les]),
        'real': dict(samples=new_real['samples'], reference_positive_cells=new_real['lwc_cloud_only_n_bins'],
                     cloudy_samples=new_real['lwc_cloud_only_n_samples'],
                     legacy_stage2_mae=old_real[field_real], conserved_stage2_mae=new_real[field_real]),
    }
    for row in results.values():
        row['change_g_m3'] = row['conserved_stage2_mae'] - row['legacy_stage2_mae']
        row['change_percent'] = 100 * row['change_g_m3'] / row['legacy_stage2_mae']
    lines = [
        '# Stage 2 柱 LWP 守恒重训结果', '',
        '| 评测集 | 原 Stage 2 | 守恒 Stage 2 | 变化 | 正 LWC 参考格数 |',
        '| --- | ---: | ---: | ---: | ---: |',
    ]
    for label, row in zip(('LES 验证（153 组）', 'Cloudnet 真实测试（1,598 组）'), results.values(), strict=True):
        lines.append(f"| {label} | {row['legacy_stage2_mae']:.6f} | {row['conserved_stage2_mae']:.6f} | "
                     f"{row['change_g_m3']:+.6f} ({row['change_percent']:+.1f}%) | "
                     f"{row['reference_positive_cells']:,} |")
    lines += ['', '表中均为云内 LWC MAE，单位 g/m³。两侧使用相同的 Stage 1 权重、样本和评分掩码。']
    (run / 'comparison.json').write_text(json.dumps(results, indent=2, allow_nan=False) + '\n')
    (run / 'comparison.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    compare(args.baseline, args.run)
