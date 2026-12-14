"""Existing fixed LES metrics plus physical column metrics and explicit denominators."""
import torch
from stage2_3dgs.revision3.les_selection import LESMetrics as Original

class LESMetrics(Original):
    def __init__(self,plan,thresholds,device):
        super().__init__(plan,thresholds,device)
        self.physical=torch.zeros((len(thresholds),6),device=device,dtype=torch.float64)
        self.truth_cloud_columns=0
        self.columns=[]
    @torch.no_grad()
    def add(self,sid,vol,gt):
        super().add(sid,vol,gt)
        xy=torch.as_tensor(self.plan['lower_left_xy'][sid],device=vol.device)
        x,y=(xy[:,None]+self.offset).unbind(-1)
        raw=vol[x,y]; truth=gt[x,y].mean(1); wet=truth>0; present=wet.any(-1)
        self.truth_cloud_columns+=int(present.sum())
        z=torch.arange(160,device=vol.device)
        true_top=torch.where(wet,z+1,0).amax(-1)*25.
        true_base=torch.where(wet,z,160).amin(-1)*25.
        for j,cut in enumerate(self.thresholds):
            col=torch.where(raw>cut/1000.,raw,0.).mean(1)
            pwet=col>0; common=present&pwet.any(-1)
            top=torch.where(pwet,z+1,0).amax(-1)*25.
            base=torch.where(pwet,z,160).amin(-1)*25.
            self.physical[j]+=torch.stack(((25*(col.sum(-1)-truth.sum(-1))).abs().sum(),
                ((top-true_top).abs()*present).sum(),((top-true_top).abs()*common).sum(),
                ((base-true_base).abs()*common).sum(),common.sum(),present.sum())).double()
        self.columns.append((sid,raw.cpu(),truth.cpu()))
    def finish(self):
        result=super().finish()
        for row,(lwp,fixed,paired,base,ncommon,ntruth) in zip(result['grid'],self.physical.tolist()):
            row.update(lwp_mae_kg_m2=lwp/self.plan['columns'],cth_fixed_mae_m=fixed/max(1,ntruth),
                       cth_detected_mae_m=paired/ncommon if ncommon else None,
                       cbh_detected_mae_m=base/ncommon if ncommon else None,
                       height_common_columns=int(ncommon),height_truth_columns=int(ntruth))
        result['cth_fixed_definition']='all GT-cloudy columns, predicted clear assigned CTH=0; outer voxel faces'
        return result
