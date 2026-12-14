"""Normalized whole-scene losses in SI units, on the original anchor geometry."""
import torch

NAMES = ("L_w_lwc", "L_lwp_gt", "L_sparse", "L_col_max")


def objective(pred, truth, coarse, amplitude, cfg, scales):
    if any(t.shape != (200, 200, 160) for t in (pred, truth, coarse)):
        raise ValueError("Expected full XYZ volumes")
    if any(t.dtype != torch.float32 for t in (pred, truth, coarse, amplitude)):
        raise TypeError("Loss inputs must be FP32")
    with torch.autocast(pred.device.type, enabled=False):
        error = (pred - truth).abs()
        cloudy = truth > 0
        n = cloudy.sum()
        wet_weight = torch.where(coarse > 0, cfg["cloud_hit"], cfg["cloud_miss"])
        if cfg["under_weight"] != 1.:
            wet_weight = wet_weight * torch.where(pred < truth, cfg["under_weight"], 1.)
        wet_error = (error * cloudy * wet_weight).sum() / n.clamp_min(1)
        clear_error = (error * ~cloudy).sum() / (cloudy.numel() - n).clamp_min(1)
        lwc = wet_error + cfg["clear"] * scales["cloud_lwc"] / scales["all_lwc"] * clear_error
        lwp = (25. * pred.sum(-1) - 25. * truth.sum(-1)).abs().mean()
        sparse = amplitude.abs().mean()
        truth_peak = truth.amax(-1)
        wet_columns = truth_peak > 0
        peak = ((pred.amax(-1) - truth_peak).abs() * wet_columns).sum() / wet_columns.sum().clamp_min(1)
        raw = torch.stack((lwc, lwp, sparse, peak))
        weighted = raw * raw.new_tensor((1. / scales["cloud_lwc"], cfg["lwp"] / scales["lwp"],
                                         cfg["sparse"] / scales["cloud_lwc"],
                                         cfg["peak_weight"] / scales["cloud_lwc"]))
        return raw, weighted, weighted.sum()
