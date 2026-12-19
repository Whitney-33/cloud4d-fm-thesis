"""Replay six VIP-CT floors from the released four columns, or run one new GPU pass.

python -m stage2_3dgs_fm_v2.scripts.vipct_real_sweep
python -m stage2_3dgs_fm_v2.scripts.vipct_real_sweep --infer
See results/vipct_sweep/README.md for inputs and output locations.
"""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile

import numpy as np

from stage2_3dgs_fm_v2 import ROOT, RUNS
from stage2_3dgs_fm_v2.scripts.vipct_thresholds import MAIN_CUTOFF, THRESHOLDS, stem
from stage2_3dgs_fm_v2.scripts.vipct_align import sweep_table
from src.evaluate_real import HEIGHTS, radar_prediction, score, summarize

FLOORS = (0., *THRESHOLDS)
RELEASE = ROOT / 'results/vipct_sweep'
PROTOCOL = ROOT / 'results/vipct/protocol.json'
REFERENCE = ROOT / 'stage2_3dgs/runs/reference/sample_ids.json'
MANIFEST = ROOT / 'data/Cloud4D_match_results/cloud4d_paired_testset.jsonl'


def read(path):
    return json.loads(path.read_text())


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def average_columns(raw, cutoff):
    """Signed g/m³ (sample, neighbour, height) to nonnegative kg/m³ (sample, height)."""
    return np.where(raw > cutoff, raw, 0.).mean(axis=1, dtype=np.float32) / 1000.


def released_rows(name, ids):
    """Read by ID rather than relying on the order inside the tar archive."""
    with tarfile.open(ROOT / 'results' / name / 'samples.tar.gz') as tar:
        rows = [json.load(tar.extractfile(item)) for item in tar if item.isfile()]
    by_id = {r['sample_id']: r for r in rows}
    if len(rows) != len(ids) or set(by_id) != set(ids):
        raise ValueError(f'{name}: sample list differs from the reference')
    return [by_id[sid] for sid in ids]


def rescore(reference, column):
    """Reuse the already QC-masked Cloudnet bins. Recompute all prediction fields."""
    heights = reference['height_m_agl']
    return dict(reference, prediction=radar_prediction(column, 0.),
                model_lwc_g_m3=(column * 1000).tolist(),
                lwc_prediction_g_m3=(np.interp(heights, HEIGHTS, column) * 1000).tolist())


def load_manifest(path, protocol):
    if sha256(path) != protocol['testset_sha256']:
        raise ValueError('Manifest checksum differs from the released test split')
    with path.open() as f:
        rows = [s for s in map(json.loads, f) if s['labels']['qc_ok'] is True]
    by_id = {s['sample_id']: s for s in rows}
    if len(rows) != len(protocol['sample_ids']) or set(by_id) != set(protocol['sample_ids']):
        raise ValueError('Unexpected QC sample list')
    return [by_id[sid] for sid in protocol['sample_ids']]


def main(args):
    protocol = read(PROTOCOL)
    ids = read(REFERENCE)
    summary = read(RELEASE / 'summary.json')
    les = read(RELEASE / 'les_validation.json')
    checkpoint = les['checkpoint_sha256']
    if (protocol['threshold'] != 0 or len(ids) != len(set(ids)) or len(ids) != 1598
            or protocol['sample_ids'] != ids or summary['sample_ids'] != ids
            or summary['checkpoint_sha256'] != checkpoint or summary['thresholds_g_m3'] != list(FLOORS)
            or summary['main_cutoff_g_m3'] != MAIN_CUTOFF or les['chosen']['cutoff_g_m3'] != MAIN_CUTOFF):
        raise ValueError('Unexpected evaluation protocol, checkpoint or threshold selection')
    output = args.output.resolve()
    if output.is_relative_to((ROOT / 'results').resolve()):
        raise ValueError('Choose an output folder outside the released results')
    output.mkdir(parents=True, exist_ok=True)
    references = released_rows('vipct_raw', ids)
    samples = load_manifest(args.manifest or MANIFEST, protocol) if args.infer or args.manifest else None
    if args.infer:
        from stage2_3dgs_fm_v2.scripts.vipct_infer import infer
        source = output / 'four_columns.npz'
        infer(protocol, samples, checkpoint, source)
    else:
        source = args.cache or RELEASE / 'four_columns.npz'
    digest = sha256(source)
    if not args.infer and not args.cache and digest != summary['raw_sha256']:
        raise ValueError('Released four-column cache checksum mismatch')
    with np.load(source, allow_pickle=False) as data:
        for key, expected in dict(sample_ids=ids, radar_indices=protocol['radar_indices'],
                                  height_m_agl=HEIGHTS, forward_count=len(ids), checkpoint_sha256=checkpoint,
                                  adapter_sha256=protocol['adapter_sha256'], testset_sha256=protocol['testset_sha256']).items():
            np.testing.assert_array_equal(data[key], expected)
        raw = data['prediction_g_m3']
        if raw.shape != (len(ids), 4, 160) or not np.isfinite(raw).all():
            raise ValueError('Invalid four-column predictions')
        np.testing.assert_array_equal(data['lwc_kg_m3'], np.maximum(raw, 0) / 1000.)
    audit, results = {}, {}
    for t in FLOORS:
        key = stem(t)
        folder = output / key
        folder.mkdir(exist_ok=True)
        cols = average_columns(raw, t)
        records = [rescore(ref, col) for ref, col in zip(references, cols, strict=True)]
        if samples is not None:
            direct = [score(s, c, 0.) for s, c in zip(samples, cols, strict=True)]
            if direct != records:
                raise ValueError(f'{key}: original manifest and cached references disagree')
        metrics = summarize(records)
        results[key] = metrics
        with np.load(RELEASE / key / 'radar_columns.npz') as ref:
            np.testing.assert_array_equal(ref['sample_ids'], ids)
            diff = np.abs(cols - ref['lwc_kg_m3'])
        audit[key] = dict(changed_bins=int(np.count_nonzero(diff)), max_abs_g_m3=float(diff.max() * 1000),
                          metrics_exact=metrics == read(RELEASE / key / 'metrics.json'))
        if digest == summary['raw_sha256']:
            if audit[key]['changed_bins'] or not audit[key]['metrics_exact']:
                raise ValueError(f'{key}: released results could not be reproduced')
            if t in (0., MAIN_CUTOFF):
                baseline = references if not t else released_rows('vipct', ids)
                if records != baseline:
                    raise ValueError(f'{key}: per-sample archive mismatch')
        np.savez_compressed(folder / 'radar_columns.npz', sample_ids=ids, lwc_kg_m3=cols)
        with (folder / 'predictions.jsonl').open('w') as f:
            for row in records:
                f.write(json.dumps(row, allow_nan=False) + '\n')
        write(folder / 'metrics.json', metrics)
        write(folder / 'config.json', dict(sample_ids=ids, threshold=0., density_cutoff_g_m3=t or None,
              main=t == MAIN_CUTOFF, raw_sha256=digest, checkpoint_sha256=checkpoint,
              testset_sha256=protocol['testset_sha256'], radar_indices=protocol['radar_indices']))
        print(key, metrics['occ_counts'], metrics['occ_f1'], audit[key], flush=True)
    sweep_table(output, ids, references, digest)
    write(output / 'summary.json', dict(raw_sha256=digest, checkpoint_sha256=checkpoint, sample_ids=ids,
          main_cutoff_g_m3=MAIN_CUTOFF, thresholds_g_m3=FLOORS, metrics=results, vs_release=audit))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    opts = parser.add_mutually_exclusive_group()
    opts.add_argument('--infer', action='store_true', help='Run one fresh pass with the released GPU weights')
    opts.add_argument('--cache', type=Path, help='Rescore a saved four_columns.npz')
    parser.add_argument('--manifest', type=Path, help='Also check every record against the original Cloudnet manifest')
    parser.add_argument('--output', type=Path, default=RUNS / 'vipct_real_sweep')
    main(parser.parse_args())
