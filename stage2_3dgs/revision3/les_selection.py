"""Use the frozen LES column plan for both selection and strong-cloud peak diagnostics."""
import math

import torch

from stage2_3dgs.scripts.les_metrics import LESMetrics as OriginalMetrics
from stage2_3dgs.scripts.les_metrics import best_for_floor


class LESMetrics(OriginalMetrics):
    """Keep the original scores intact; add peak statistics on the same 2x2 columns."""

    @torch.no_grad()
    def __init__(self, plan, thresholds, device):
        super().__init__(plan, thresholds, device)
        self.strong_count = torch.zeros((), device=device, dtype=torch.int64)
        self.truth_peak_sum = torch.zeros((), device=device, dtype=torch.float64)
        self.peak_sums = torch.zeros((len(thresholds), 2), device=device, dtype=torch.float64)

    @torch.no_grad()
    def add(self, sid, vol, gt):
        super().add(sid, vol, gt)
        xy = torch.as_tensor(self.plan['lower_left_xy'][sid], device=vol.device)
        x, y = (xy[:, None] + self.offset).unbind(-1)
        truth_peak = gt[x, y].mean(1).amax(-1) * 1000.0
        strong = truth_peak > 1.0
        self.strong_count += strong.sum()
        self.truth_peak_sum += (truth_peak * strong).sum(dtype=torch.float64)
        raw = vol[x, y]
        for j, cutoff in enumerate(self.thresholds):
            column = torch.where(raw > cutoff / 1000.0, raw, 0.).mean(1)
            predicted_peak = column.amax(-1) * 1000.0
            self.peak_sums[j, 0] += (predicted_peak * strong).sum(dtype=torch.float64)
            self.peak_sums[j, 1] += ((predicted_peak - truth_peak).abs() * strong).sum(dtype=torch.float64)

    def finish(self):
        result = super().finish()
        count = int(self.strong_count.item())
        if not count:
            raise ValueError('No LES columns with a truth peak above 1 g/m3')
        true_mean = self.truth_peak_sum.item() / count
        for row, (pred_sum, error_sum) in zip(result['grid'], self.peak_sums.tolist()):
            pred_mean = pred_sum / count
            row.update(strong_columns=count, strong_truth_peak_mean_g_m3=true_mean,
                       strong_pred_peak_mean_g_m3=pred_mean, strong_peak_bias_g_m3=pred_mean-true_mean,
                       strong_peak_mae_g_m3=error_sum/count)
        return result


def _midpoint_row(report, floor):
    if (report['step'], report['scenes'], report['columns'], report['cloud_column_bins']) != (5000, 153, 4896, 17451):
        raise ValueError('Promotion requires the exact 5,000-step locked LES cohort')
    for row in report['grid']:
        if row['strong_columns'] != 105 or row['step'] != 5000:
            raise ValueError('Incorrect strong-cloud cohort or checkpoint step')
        if not all(math.isfinite(row[k]) for k in ('cloud_column_mae', 'f1', 'strong_truth_peak_mean_g_m3',
                                                   'strong_pred_peak_mean_g_m3', 'strong_peak_mae_g_m3')):
            raise ValueError('Nonfinite validation result')
    return best_for_floor(report['grid'], floor) or best_for_floor(report['grid'], floor-.015)


def promotion_report(candidates, old_reference, floor):
    """Compare exact 5k endpoints; rank the eligible endpoints by LWC first.

    candidates maps candidate IDs to validation_05000.json dictionaries for all
    pilot-qualified candidates. old_reference is old_gaussian_05000.json.
    The final 30k winner is selected separately using the original strict rule.
    """
    if not candidates or len(candidates) > 3 or not 0.015 < floor <= 1.:
        raise ValueError('Invalid promotion cohort or LES F1 floor')
    old = _midpoint_row(old_reference, floor)
    if old is None:
        raise ValueError('The old Gaussian has no comparable 5,000-step operating point')
    old_gap = abs(old['strong_pred_peak_mean_g_m3'] - old['strong_truth_peak_mean_g_m3'])
    outcomes = {}
    eligible = []
    for name, result in sorted(candidates.items()):
        if [r['cutoff_g_m3'] for r in result['grid']] != [r['cutoff_g_m3'] for r in old_reference['grid']]:
            raise ValueError(f'{name}: changed validation thresholds')
        row = _midpoint_row(result, floor)
        if row is None:
            outcomes[name] = dict(eligible=False, reason='below_near_f1_floor', operating_point=None)
            continue
        if not math.isclose(row['strong_truth_peak_mean_g_m3'], old['strong_truth_peak_mean_g_m3'], abs_tol=1e-6):
            raise ValueError(f'{name}: strong-cloud reference peaks differ')
        gap = abs(row['strong_pred_peak_mean_g_m3'] - row['strong_truth_peak_mean_g_m3'])
        mae_gain = old['cloud_column_mae'] - row['cloud_column_mae']
        peak_gain = 1.-gap/old_gap if old_gap > 0. else None
        peak_passed = peak_gain is not None and peak_gain >= .10 and row['strong_peak_mae_g_m3'] <= old['strong_peak_mae_g_m3']
        passed = mae_gain > 0. or peak_passed
        outcomes[name] = dict(eligible=passed, operating_point=row, cloud_mae_reduction_g_m3=mae_gain,
                              strong_mean_peak_gap_reduction_fraction=peak_gain, strong_peak_gate=peak_passed,
                              matched_old_step=5000)
        if passed:
            eligible.append((row['cloud_column_mae'], row['strong_peak_mae_g_m3'], -row['f1'], name))
    winner = min(eligible)[-1] if eligible else None
    return dict(winner=winner, old_operating_point=old, candidates=outcomes, step=5000,
                f1_floor=floor, near_floor=floor-.015, minimum_peak_gap_reduction_fraction=.10)
