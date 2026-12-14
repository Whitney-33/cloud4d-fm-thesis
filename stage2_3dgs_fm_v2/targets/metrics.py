"""Pooled full-scene LES fit metrics, following the LES protocol conventions.

Cutoff is applied to each native voxel first, then four adjacent native columns are
averaged (non-overlapping 2x2 columns over the whole 5x5 km scene). Units: LWC g/m3,
LWP kg/m2, heights m. Errors are pooled over all scenes before dividing.
"""
import torch

CUTOFFS = (0., .0025, .005, .01)  # g/m3
STRONG = 1.0  # g/m3, truth 2x2 column peak


def columns(v):
    """(200,200,160) -> (100,100,160) mean over 2x2 native columns."""
    return v.reshape(100, 2, 100, 2, 160).mean((1, 3))


def heights(col):
    """Top face / base of nonzero columns in metres; mask of nonzero columns."""
    wet = col > 0
    z = torch.arange(col.shape[-1], device=col.device)
    top = torch.where(wet, z + 1, 0).amax(-1) * 25.
    base = torch.where(wet, z, col.shape[-1]).amin(-1) * 25.
    return top, base, wet.any(-1)


class FitMetrics:
    def __init__(self, cutoffs=CUTOFFS):
        self.cutoffs = list(cutoffs)
        self.s = [dict(vox_err=0., vox_n=0, col_err=0., col_n=0, all_err=0., all_n=0, tp=0, fp=0, fn=0, tn=0,
                       lwp_err=0., lwp_n=0, cth_err=0., cbh_err=0., h_n=0, strong_n=0, strong_truth=0.,
                       strong_pred=0., strong_abs=0., ratios=[], thick_pred=0., thick_true=0.)
                  for _ in self.cutoffs]
        self.scenes = []

    @torch.no_grad()
    def add(self, sid, pred, truth):
        pred, truth = pred.float() * 1000., truth.float() * 1000.  # g/m3
        self.scenes.append(sid)
        wet = truth > 0
        tcol = columns(truth)
        tw = tcol > 0
        tpeak = tcol.amax(-1)
        strong = tpeak > STRONG
        ttop, tbase, tocc = heights(tcol)
        tlwp = .025 * tcol.sum(-1)  # 25 m * g/m3 -> kg/m2
        for c, s in zip(self.cutoffs, self.s):
            p = torch.where(pred > c, pred, 0.)
            err = (p - truth).abs()
            s['vox_err'] += float(err[wet].sum(dtype=torch.float64)); s['vox_n'] += int(wet.sum())
            s['all_err'] += float(err.sum(dtype=torch.float64)); s['all_n'] += err.numel()
            pcol = columns(p)
            s['col_err'] += float((pcol - tcol).abs()[tw].sum(dtype=torch.float64)); s['col_n'] += int(tw.sum())
            ptop, pbase, pocc = heights(pcol)
            s['tp'] += int((tocc & pocc).sum()); s['fp'] += int((~tocc & pocc).sum())
            s['fn'] += int((tocc & ~pocc).sum()); s['tn'] += int((~tocc & ~pocc).sum())
            s['lwp_err'] += float((.025 * pcol.sum(-1) - tlwp).abs().sum(dtype=torch.float64))
            s['lwp_n'] += tlwp.numel()
            both = tocc & pocc
            s['cth_err'] += float((ptop - ttop).abs()[both].sum()); s['cbh_err'] += float((pbase - tbase).abs()[both].sum())
            s['thick_pred'] += float((ptop - pbase)[both].sum()); s['thick_true'] += float((ttop - tbase)[both].sum())
            s['h_n'] += int(both.sum())
            ppeak = pcol.amax(-1)
            s['strong_n'] += int(strong.sum()); s['strong_truth'] += float(tpeak[strong].sum())
            s['strong_pred'] += float(ppeak[strong].sum()); s['strong_abs'] += float((ppeak - tpeak).abs()[strong].sum())
            s['ratios'].extend((ppeak[strong] / tpeak[strong]).tolist())

    def finish(self):
        rows = []
        for c, s in zip(self.cutoffs, self.s):
            d = lambda a, b: a / b if b else float('nan')
            r = sorted(s['ratios'])
            rows.append(dict(
                cutoff_g_m3=c,
                cloud_voxel_mae=d(s['vox_err'], s['vox_n']), cloud_column_mae=d(s['col_err'], s['col_n']),
                all_voxel_mae=d(s['all_err'], s['all_n']),
                f1=d(2 * s['tp'], 2 * s['tp'] + s['fp'] + s['fn']), precision=d(s['tp'], s['tp'] + s['fp']),
                recall=d(s['tp'], s['tp'] + s['fn']), tp=s['tp'], fp=s['fp'], fn=s['fn'], tn=s['tn'],
                lwp_mae_kg_m2=d(s['lwp_err'], s['lwp_n']), cth_mae_m=d(s['cth_err'], s['h_n']),
                cbh_mae_m=d(s['cbh_err'], s['h_n']), thickness_ratio=d(s['thick_pred'], s['thick_true']),
                height_columns=s['h_n'], strong_columns=s['strong_n'],
                strong_truth_peak_mean=d(s['strong_truth'], s['strong_n']),
                strong_pred_peak_mean=d(s['strong_pred'], s['strong_n']),
                strong_peak_recovery=d(s['strong_pred'], s['strong_truth']),
                strong_peak_ratio_median=r[len(r) // 2] if r else float('nan'),
                strong_peak_mae=d(s['strong_abs'], s['strong_n'])))
        return dict(scenes=len(self.scenes), units=dict(lwc='g/m3', lwp='kg/m2', height='m'), grid=rows)


def best(result):
    """Operating point with the lowest cloudy 2x2-column MAE."""
    return min(result['grid'], key=lambda r: (r['cloud_column_mae'], -r['f1']))
