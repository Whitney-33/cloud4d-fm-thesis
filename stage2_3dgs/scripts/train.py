"""Run a reproducibly seeded candidate in pilot, mid or promoted long phase."""
import argparse
from contextlib import contextmanager
import fcntl
import json
import math
from pathlib import Path
import random
import re
import statistics
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
from stage2_3dgs.paths import PACKAGE, ROOT, RUNS, REFERENCE, S1
from stage2_3dgs.models.field import OnlineGaussian, FORMAT
from stage2_3dgs.losses.whole_field import objective, NAMES
from stage2_3dgs.ops.splat import verify_splat
from stage2_3dgs.scripts.data import dataset, inputs, single, Visits, TrainScenes
from stage2_3dgs.scripts.protocol import digest
from stage2_3dgs.scripts.les_metrics import LESMetrics, best_for_floor
from evaluate_real import write_json

read=lambda path: json.loads(path.read_text())
PROBES=(8,46,84,124)


def snapshot(out,cfg,plan):
    files=sorted(PACKAGE.glob('*.py'))+sum((sorted((PACKAGE/d).glob('*.py')) for d in
                       ('models','ops','losses','scripts')),[])
    files.extend(ROOT/'src'/f for f in ('models.py','train.py','utils.py','sparse_cnn.py','data.py','augmentor.py','evaluate_real.py'))
    files.extend(sorted((ROOT/'src/sparse').rglob('*.py')))
    hashes={str(f.relative_to(ROOT)):digest(f) for f in files}
    meta=dict(cfg=cfg,files=hashes,les_plan=digest(REFERENCE/'les_plan.json'),
              scales=digest(REFERENCE/'train_scales.json'),baseline=digest(REFERENCE/'les_baseline.json'),
              stage1=read(REFERENCE/'identity.json')['stage1_sha256'],torch=str(torch.__version__),
              gpu=torch.cuda.get_device_name(),optim='fused Adam; constant learning rate; clip gradient norm 1')
    assert meta['stage1']==digest(S1) and len(plan['train_ids'])==1370
    path=out/'manifest.json'
    if path.exists() and read(path)!=meta:
        raise ValueError('Different code, configuration or data for this candidate')
    write_json(path,meta)
    # Archive the actual source as well as hashes. Prevent future edits invalidating the run record.
    archive=out/'source'
    for file in files:
        rel=file.relative_to(ROOT)
        target=archive/rel
        if not target.exists():
            target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes(file.read_bytes())
        if digest(target)!=hashes[str(rel)]:
            raise ValueError(target)
    return digest(path)


@contextmanager
def budget_lock():
    with (RUNS/'experiment.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield


def save(path,obj):
    tmp=path.with_suffix('.part')
    torch.save(obj,tmp)
    tmp.replace(path)


def committed_log(path, step):
    """Keep only updates represented by the committed optimizer state."""
    if not path.exists():
        if step:
            raise ValueError('Missing committed optimizer log')
        return []
    with path.open() as stream:
        rows=[]
        for expected in range(1,step+1):
            line=stream.readline()
            if not line:
                raise ValueError(f'Missing optimizer record {expected}')
            row=json.loads(line)
            if row['step']!=expected:
                raise ValueError(f'Unexpected optimizer record for step {expected}')
            rows.append(row)
        extra=bool(stream.read(1))
    if extra:
        tmp=path.with_suffix('.part')
        tmp.write_text(''.join(json.dumps(row)+'\n' for row in rows))
        tmp.replace(path)
    return rows


def publish_best(out, best):
    # Each winner gets its own immutable generation for this committed step.
    # A crash before resume.pt is replaced therefore preserves the preceding winner.
    if best is not None:
        weight=out/'winning_weights'/f"step_{best['step']:05d}.pt"
        public=out/'stage2_best.pt'
        if not public.exists() or not weight.samefile(public):
            staging=out/'stage2_best.pending'
            staging.unlink(missing_ok=True)
            staging.hardlink_to(weight)
            staging.replace(public)
    write_json(out/'best.json',dict(eligible=best))


def host_rng_state():
    generator,keys,position,has_gauss,cached=np.random.get_state()
    return {'python':random.getstate(), 'numpy':(generator,keys.tolist(),position,has_gauss,cached)}


def restore_host_rng(state):
    random.setstate(state['python'])
    generator,keys,position,has_gauss,cached=state['numpy']
    np.random.set_state((generator,np.asarray(keys,dtype=np.uint32),position,has_gauss,cached))


def export(model,step,cut):
    return dict(format=FORMAT,field=model.field.state_dict(),step=step,cutoff_kg_m3=cut/1000)


def trend_row(result,floor):
    near=best_for_floor(result['grid'],floor-.02)
    return near or max(result['grid'],key=lambda r:(r['f1'],-r['cloud_column_mae']))


def decision(history,base):
    floor=base['f1']
    recent=history[-3:]
    if len(recent)<3 or recent[-1]['step']<3000:
        return 'continue'
    rows=[trend_row(v,floor) for v in recent]
    errors=[r['cloud_column_mae'] for r in rows]
    train=[v['training_loss'] for v in recent]
    improving=errors[0]>errors[1]>errors[2]
    cls=[r['f1'] for r in rows]
    passing=[r for v in history for r in v['grid'] if r['f1']>=floor]
    strong=any(r['cloud_column_mae']<base['cloud_column_mae'] for r in passing)
    if strong and (improving or recent[-1]['step']==5000):
        return 'promote_a'
    earlier=[trend_row(v,floor)['cloud_column_mae'] for v in history[:-3]]
    stagnant=earlier and min(errors)>=min(earlier)
    overfit=(train[0]>train[1]>train[2] and errors[0]<errors[1]<errors[2] and cls[2]<=cls[0])
    near=all(r['f1']>=floor-.02 for r in rows)
    if recent[-1]['step']==5000:
        return 'promote_b' if near and improving and not overfit else 'retire'
    if not strong and (overfit or (stagnant and all(v['eligible'] is None for v in recent))):
        return 'retire'
    return 'continue'


@torch.inference_mode()
def fixed(model,ds,geo,cfg,scales):
    model.eval()
    rows=[]
    for i in PROBES:
        img,ref=single(ds,i)
        pred,amp,coarse=model.scene(img,*geo)
        raw,_,total=objective(pred,ref,coarse,amp,cfg,scales)
        wet=ref>0
        rows.append(torch.cat((raw,total[None],((pred-ref).abs()*wet).sum()[None],
                               wet.sum()[None].float())))
    model.train()
    result=torch.stack(rows)
    return dict(raw_and_total=result[:,:4].mean(0).tolist(),
                cloudy_mae_g_m3=float(1000*result[:,4].sum()/result[:,5].sum()),
                ids=[Path(ds.files[i]).stem for i in PROBES])


@torch.inference_mode()
def validation(model,loader,geo,plan,base,step,training_loss):
    scores=LESMetrics(plan,plan['thresholds_g_m3'],'cuda')
    model.eval()
    for i,row in enumerate(loader):
        image,gt=inputs(row)
        p,_,_=model.scene(image,*geo)
        scores.add(Path(loader.dataset.files[i]).stem,p,gt)
    model.train()
    result=scores.finish()
    for r in result['grid']: r['step']=step
    result.update(step=step,training_loss=training_loss,eligible=best_for_floor(result['grid'],base['f1']))
    return result


def run(cfg,phase):
    name=cfg['candidate']
    if not re.fullmatch(r'candidate_0[1-5]',name): raise ValueError('Candidate ID exceeds budget')
    if (cfg['accumulation'],cfg['pilot_updates'],cfg['mid_min'],cfg['mid_max'],cfg['total_updates'])!=(4,50,3000,5000,30000):
        raise ValueError('Unexpected experiment budget')
    out=RUNS/name
    promotion=RUNS/'long_candidate.json'
    if promotion.exists() and read(promotion)['candidate']!=name:
        raise RuntimeError('Long-training budget already committed')
    if phase=='long' and (not (out/'mid.json').exists() or read(out/'mid.json')['status'] not in ('promote_a','promote_b')):
        raise ValueError('Candidate has not passed the LES promotion gate')
    if phase=='mid' and (out/'mid.json').exists():
        print(read(out/'mid.json'),flush=True)
        return
    if phase!='pilot' and not (out/'pilot.json').is_file():
        raise ValueError('Pilot required')
    out.mkdir(exist_ok=True)
    plan=read(REFERENCE/'les_plan.json')
    if digest(PACKAGE/'scripts/les_metrics.py')!=plan['score_sha256']:
        raise ValueError('Scoring protocol changed')
    scales=read(REFERENCE/'train_scales.json')
    base_run=read(REFERENCE/'les_baseline.json')
    assert base_run['plan_sha256']==scales['plan_sha256']==digest(REFERENCE/'les_plan.json')
    base=base_run['grid'][0]
    sig=snapshot(out,cfg,plan)
    if phase=='long' and not promotion.exists():
        write_json(promotion,dict(candidate=name,signature=sig))
    if phase=='long' and read(promotion)['signature']!=sig: raise RuntimeError('Long-training config changed')
    state_file=out/'resume.pt'
    if phase!='pilot' and not state_file.exists(): raise ValueError('Missing candidate resume state')
    torch.set_num_threads(6)
    seed=cfg['seed']
    assert seed==6419
    torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
    train=dataset('train',True);val=dataset('val')
    assert [Path(f).stem for f in train.files]==plan['train_ids']
    assert [Path(f).stem for f in val.files]==plan['val_ids']
    geo=(torch.cat((train.left_pixel_coords,train.right_pixel_coords))[None].cuda(),
         torch.cat((train.left_valid_coords,train.right_valid_coords))[None].cuda())
    for attr in train._projection_data:
        if hasattr(train,attr): delattr(train,attr)
    train._projection_data.clear()
    model=OnlineGaussian().cuda().train()
    opt=torch.optim.Adam(model.field.parameters(),lr=cfg['lr'],fused=True)
    start=0; best=None
    if state_file.exists():
        ck=torch.load(state_file,map_location='cpu',weights_only=True)
        if ck['signature']!=sig: raise ValueError('Checkpoint signature mismatch')
        model.field.load_state_dict(ck['field']); opt.load_state_dict(ck['optimizer'])
        start=ck['step'];best=ck['best']
        restore_host_rng(ck['host_rng'])
        if start>=500:
            publish_best(out,best)
        if 'phase_report' in ck:
            name_report,data=ck['phase_report']
            if not (out/name_report).exists(): write_json(out/name_report,data)
        torch.set_rng_state(ck['rng']);torch.cuda.set_rng_state(ck['cuda_rng'])
        del ck
    target={'pilot':50,'mid':5000,'long':30000}[phase]
    if phase=='mid' and (out/'mid.json').exists():
        return
    if phase=='mid' and start<50:
        raise RuntimeError('Pilot checkpoint has fewer than 50 updates; finish pilot recovery first')
    if phase=='long' and start<read(out/'mid.json')['step']:
        raise RuntimeError('Promotion checkpoint not fully committed; recover mid phase first')
    if start>=target:
        marker={'pilot':'pilot.json','mid':'mid.json','long':'stage2_final.pt'}[phase]
        if not (out/marker).is_file(): raise ValueError('Phase output missing')
        return
    if model.frozen.training or any(p.requires_grad for p in model.frozen.parameters()):
        raise RuntimeError('Stage 1 is not frozen')
    if phase=='pilot' and not (out/'pilot_start.json').is_file():
        write_json(out/'pilot_start.json',dict(fixed=fixed(model,val,geo,cfg,scales),
                   splat=verify_splat(),initialization='random; no history weights',seed=seed))
    ds=TrainScenes(train)
    loader=DataLoader(ds,batch_size=1,sampler=Visits(len(ds),4*start,4*target),num_workers=4,
                      prefetch_factor=1,pin_memory=True,generator=torch.Generator().manual_seed(seed))
    val_loader=DataLoader(val,batch_size=1,num_workers=2,prefetch_factor=1,pin_memory=True,
                          persistent_workers=True,generator=torch.Generator().manual_seed(seed+1))
    it=iter(loader)
    records=out/'updates.jsonl'
    prior=committed_log(records,start)
    history=[read(p) for p in sorted(out.glob('validation_*.json')) if int(p.stem.split('_')[-1])<=start]
    torch.cuda.reset_peak_memory_stats()
    with records.open('a',buffering=1) as log:
        for step in range(start+1,target+1):
            tick=time.monotonic()
            opt.zero_grad(set_to_none=True)
            values=[];n_gauss=[];grad_diag=[]
            for micro in range(4):
                images,gt=inputs(next(it))
                pred,amps,coarse=model.scene(images,*geo)
                raw,contrib,total=objective(pred,gt,coarse,amps,cfg,scales)
                if not torch.isfinite(total): raise FloatingPointError(f'Nonfinite loss at {step}')
                if phase=='pilot' and micro==0 and step in (1,25,50):
                    for term in contrib.unbind():
                        grads=torch.autograd.grad(term,model.field.head.parameters(),retain_graph=True)
                        grad_diag.append(float(torch.stack([g.norm() for g in grads]).norm()))
                    if not all(math.isfinite(v) for v in grad_diag): raise FloatingPointError('Head gradient diagnostic')
                (total/4).backward()
                n_gauss.append(amps.numel())
                values.append(torch.cat((raw.detach(),contrib.detach(),total.detach()[None])))
                del pred,amps,coarse,raw,contrib,total
            if phase=='pilot' and step in (1,25,50):
                layers=(model.field.visual_projection,model.field.embed,model.field.head[-1])
                norms=[float(m.weight.grad.norm()) for m in layers]
                if not all(math.isfinite(v) and v>0 for v in norms) or any(p.grad is not None for p in model.frozen.parameters()):
                    raise FloatingPointError('Freeze/gradient check failed')
            grad=torch.nn.utils.clip_grad_norm_(model.field.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            mean=torch.stack(values).mean(0).tolist()
            record=dict(step=step,scenes=4,raw=dict(zip(NAMES,mean[:3])),weighted=dict(zip(NAMES,mean[3:6])),
                        total=mean[6],grad=float(grad),gaussians=n_gauss,seconds=time.monotonic()-tick,
                        peak_alloc_gib=torch.cuda.max_memory_allocated()/2**30,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
            if grad_diag: record.update(head_term_grad_norms=grad_diag,projection_encoder_head_grad_norms=norms)
            log.write(json.dumps(record,allow_nan=False)+'\n');prior.append(record)
            if step%25==0 or step==start+1: print('UPDATE',step,record,flush=True)
            stop=False
            phase_report=None
            if step==50:
                report=dict(steps=50,scenes=200,fixed_after=fixed(model,val,geo,cfg,scales),
                            before=read(out/'pilot_start.json'),median_seconds=statistics.median(r['seconds'] for r in prior),
                            peak_alloc_gib=max(r['peak_alloc_gib'] for r in prior),peak_reserved_gib=max(r['peak_reserved_gib'] for r in prior),
                            gaussians_range=[min(min(r['gaussians']) for r in prior),max(max(r['gaussians']) for r in prior)],
                            raw_mean={k:statistics.mean(r['raw'][k] for r in prior) for k in NAMES},
                            weighted_mean={k:statistics.mean(r['weighted'][k] for r in prior) for k in NAMES},
                            diagnostics=[r for r in prior if 'head_term_grad_norms' in r])
                phase_report=('pilot.json',report)
            if step%500==0:
                result=validation(model,val_loader,geo,plan,base,step,statistics.mean(r['total'] for r in prior[-500:]))
                history.append(result)
                current=result['eligible']
                if current and (best is None or best_for_floor([best,current],base['f1']) is current):
                    best=current
                    winners=out/'winning_weights'
                    winners.mkdir(exist_ok=True)
                    save(winners/f'step_{step:05d}.pt',export(model,step,best['cutoff_g_m3']))
                write_json(out/f'validation_{step:05d}.json',result)
                if phase=='mid':
                    status=decision(history,base)
                    if status!='continue':
                        phase_report=('mid.json',dict(status=status,step=step,les_baseline=base,latest=result['eligible']))
                        stop=True
                print('VALIDATION',step,result['eligible'],'BEST',best,flush=True)
            if step%500==0 or (phase=='pilot' and step%10==0):
                state=dict(**export(model,step,0.),optimizer=opt.state_dict(),rng=torch.get_rng_state(),
                           cuda_rng=torch.cuda.get_rng_state(),host_rng=host_rng_state(),best=best,signature=sig)
                if (phase=='long' and step%5000==0) or step==5000:
                    save(out/f'checkpoint_{step:05d}.pt',state)
                if step==30000: save(out/'stage2_final.pt',export(model,step,0.))
                if phase_report:
                    state['phase_report']=phase_report
                save(state_file,state)
                if step%500==0: publish_best(out,best)
                if phase_report: write_json(out/phase_report[0],phase_report[1])
            if stop: break


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('candidate',type=Path)
    parser.add_argument('phase',choices=['pilot','mid','long'])
    args=parser.parse_args()
    with budget_lock(): run(read(args.candidate),args.phase)
