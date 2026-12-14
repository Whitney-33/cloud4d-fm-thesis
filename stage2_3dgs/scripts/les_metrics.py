"""Evaluate after thresholding each native voxel, then averaging four adjacent columns."""
import torch


class LESMetrics:
    def __init__(self, plan, thresholds, device):
        self.plan=plan
        self.thresholds=list(thresholds)
        self.seen=[]
        self.offset=torch.tensor(plan['offsets'],device=device)
        self.counts=torch.zeros((len(thresholds),4),device=device,dtype=torch.int64)
        self.errors=torch.zeros((len(thresholds),3),device=device,dtype=torch.float64)
        self.den=torch.zeros(3,device=device,dtype=torch.int64)

    @torch.no_grad()
    def add(self, sid, vol, gt):
        if vol.shape!=(200,200,160) or gt.shape!=vol.shape or vol.dtype!=torch.float32:
            raise ValueError('Expected a full FP32 density field')
        if sid!=self.plan['val_ids'][len(self.seen)] or not torch.isfinite(vol).all() or vol.min()<0:
            raise ValueError(f'Invalid validation input for {sid}')
        self.seen.append(sid)
        xy=torch.tensor(self.plan['lower_left_xy'][sid],device=vol.device)
        x,y=(xy[:,None]+self.offset).unbind(-1)
        truth_column=gt[x,y].mean(1)
        wet=truth_column>0
        reference=wet.any(-1)
        raw=vol[x,y]
        cloud=gt>0
        self.den+=torch.stack((wet.sum(),cloud.sum(),cloud.new_tensor(gt.numel(),dtype=torch.long)))
        # For rejected voxels the new absolute error is gt (nonnegative). Its
        # difference from raw absolute error is independent of the query cutoff.
        raw_error=(vol-gt).abs()
        delta=gt-raw_error
        raw_all=raw_error.sum(dtype=torch.float64)
        raw_cloud=(raw_error*cloud).sum(dtype=torch.float64)
        for j,cut in enumerate(self.thresholds):
            t=cut/1000.
            col=torch.where(raw>t,raw,0.).mean(1)
            pred=(col>0).any(-1)
            self.counts[j]+=torch.stack(((reference&pred).sum(),(~reference&pred).sum(),
                                          (reference&~pred).sum(),(~reference&~pred).sum()))
            discard=vol<=t
            self.errors[j]+=torch.stack((((col-truth_column).abs()*wet).sum(dtype=torch.float64),
                                         raw_cloud+(delta*(discard&cloud)).sum(dtype=torch.float64),
                                         raw_all+(delta*discard).sum(dtype=torch.float64)))

    def finish(self):
        if self.seen!=self.plan['val_ids']:
            raise RuntimeError('Incomplete or reordered validation set')
        n=self.den.tolist()
        if min(n)<=0:
            raise ValueError('No valid positive bins')
        rows=[]
        for t,(tp,fp,fn,tn),err in zip(self.thresholds,self.counts.tolist(),self.errors.tolist()):
            if tp+fp+fn+tn!=self.plan['columns']:
                raise ValueError('Incomplete column counts')
            rows.append(dict(cutoff_g_m3=t,tp=tp,fp=fp,fn=fn,tn=tn,
                             f1=2*tp/max(1,2*tp+fp+fn),precision=tp/max(1,tp+fp),
                             recall=tp/max(1,tp+fn),cloud_column_mae=1000*err[0]/n[0],
                             cloud_volume_mae=1000*err[1]/n[1],all_volume_mae=1000*err[2]/n[2]))
        return dict(scenes=len(self.seen),columns=self.plan['columns'],cloud_column_bins=n[0],
                    cloud_voxels=n[1],voxels=n[2],units='g/m3',grid=rows)


def best_for_floor(rows, floor):
    eligible=[row for row in rows if row['f1']>=floor]
    if not eligible:
        return None
    return min(eligible,key=lambda r:(r['cloud_column_mae'],-r['f1'],r.get('step',0),r['cutoff_g_m3']))
