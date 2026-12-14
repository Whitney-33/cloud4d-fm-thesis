import torch

NAMES = ('L_w_lwc', 'L_lwp_gt', 'L_sparse')


def objective(pred, truth, coarse, amplitude, cfg, scales):
    """Return SI-valued components, dimensionless contributions and scalar loss."""
    shape = (200, 200, 160)
    if any(t.shape != shape for t in (pred, truth, coarse)):
        raise ValueError('Expected complete xyz volumes')
    if any(t.dtype != torch.float32 for t in (pred, truth, coarse, amplitude)):
        raise TypeError('Densities, amplitudes and targets must be FP32')
    with torch.autocast(pred.device.type, enabled=False):
        error = (pred-truth).abs()
        cloudy = truth > 0
        n = cloudy.sum()
        wet_weight = torch.where(coarse>0, cfg['cloud_hit'], cfg['cloud_miss'])
        wet_error = (error * cloudy * wet_weight).sum()/n.clamp_min(1)
        clear_error = (error * ~cloudy).sum()/(cloudy.numel()-n).clamp_min(1)
        # Convert the normalized background term back into the same SI units as wet_error.
        lwc = wet_error + cfg['clear'] * scales['cloud_lwc']/scales['all_lwc'] * clear_error
        lwp = (25.*pred.sum(-1)-25.*truth.sum(-1)).abs().mean()
        sparse = amplitude.abs().mean()
        raw = torch.stack((lwc, lwp, sparse))
        weights = raw.new_tensor([1./scales['cloud_lwc'], cfg['lwp']/scales['lwp'],
                                  cfg['sparse']/scales['cloud_lwc']])
        weighted = raw * weights
        return raw, weighted, weighted.sum()
