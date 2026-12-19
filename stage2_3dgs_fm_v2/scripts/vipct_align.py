"""Recompute the strict, author-style and common-height statistics at each floor."""
import csv
import json

import numpy as np

from stage2_3dgs_fm_v2.scripts import real_compare as RC
from stage2_3dgs_fm_v2.scripts.vipct_thresholds import MAIN_CUTOFF, THRESHOLDS, stem

GROUPS = [(RC.METRICS, RC.values), (RC.AUTHOR, RC.author_values), (RC.HEIGHT_T, RC.height_values)]


def sweep_table(source, ids, references, raw_sha256):
    truth = {r['sample_id']: (r['cloudnet'], r['height_m_agl'], r['lwc_cloudnet_g_m3']) for r in references}
    rows = []
    for t in (0., *THRESHOLDS):
        d = source / stem(t)
        cfg = RC.read(d / 'config.json')
        if (cfg['density_cutoff_g_m3'] or 0.) != t or cfg['raw_sha256'] != raw_sha256:
            raise ValueError(f'Mismatched cache or density cutoff at {t}')
        total = np.zeros(RC.K)
        with (d / 'predictions.jsonl').open() as f:
            for sid, line in zip(ids, f, strict=True):
                r = json.loads(line)
                if r['sample_id'] != sid or (r['cloudnet'], r['height_m_agl'], r['lwc_cloudnet_g_m3']) != truth[sid]:
                    raise ValueError(f'Cloudnet reference mismatch at {sid}, {t}')
                total += RC.sample_row(r)
        m = RC.read(d / 'metrics.json')
        np.testing.assert_allclose(RC.values(total), [m[k] for k, _, _ in RC.METRICS], rtol=1e-9)
        counts = m['occ_counts']
        row = dict(cutoff_g_m3=t, main=t == MAIN_CUTOFF, **counts,
                   precision=counts['tp'] / (counts['tp']+counts['fp']) if counts['tp']+counts['fp'] else None,
                   recall=counts['tp'] / (counts['tp']+counts['fn']),
                   **{k:float(v) for g, f in GROUPS for (k, _, _), v in zip(g, f(total))},
                   lwc_all_mae_g_m3=m['lwc_mae_g_m3'], cbh_n=int(total[8]), cth_n=int(total[10]),
                   height_t001_n=int(total[20]), tp_valid_bins=int(total[12]), pred_cloudy_n=int(total[16]),
                   obs_cloudy_n=int(total[18]))
        rows.append(row)
    with (source / 'vipct_thresholds.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return rows
