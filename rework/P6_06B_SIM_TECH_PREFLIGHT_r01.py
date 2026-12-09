#!/usr/bin/env python3
"""Paper 6: technical-only implementation preflight. No scientific seeds or test metrics.
Uses immutable historical blobs in a temporary workspace. No historical main() runs.
The unit of optimization is one replicate (R=1), not historical multi-replicate batches.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import importlib.metadata as metadata
import json
import os
import platform
from pathlib import Path
import subprocess
import sys
import tempfile
import traceback
import warnings
import zipfile
from collections import Counter
from datetime import datetime, timezone
from dataclasses import dataclass

BASE = '7622f715a9ec8e83961f1975ff6944e72d6eacb6'
PREFIX = 'P6_06B_SIM_TECH_PREFLIGHT'
SOURCES = {
 '05b_materialize_known_truth_simulation_recipes.py':'22e5695eb7774d1478e05a0d771ac269831d8921eb5c7e2bcd372eee7927b516',
 '05c_run_closed_synthetic_transfer_model_matrix.py':'0028c7965ff953b043927c14901512ead820493db5582a7b3dedbc11e42c4618',
 '05e0_freeze_posthold_controlled_transfer_mechanism.py':'028d92ff5b3966e02eff7d8b4f1ad1a6765b9d9fc1a92f5468a1e94cf2c0ffd3',
}
PROTOCOLS = {
 'P6_PROTOCOL_06A_SCIENTIFIC_DESIGN_DRAFT_r02.md':'395cde760cbe9ebe16b39f6afab80d302bdf57bfc2ffbc8561294f324754ebb8',
 'P6_PROTOCOL_06B_SIM_SIGN_DECISION_DRAFT_r01.md':'845fc94c65e17be94f84ba15538914f9f311840d5e1f6994d00509b07e702ffa',
}
# Fixed candidate technical-only namespaces; neither is a scientific seed band.
TECH_DATA_BASE = 1_500_000_000
TECH_MODEL_BASE = 1_510_000_000
METHODS = ('M0_HIST_B0','M1_POS','M1_NEG','M1_TRAIN_SIGN','M1_TRAIN_SIGN_ABSTAIN','M2_HIST_A1')
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'


def require(condition, message):
    if not bool(condition):
        raise RuntimeError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def json_write(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False)+'\n', encoding='utf-8')


def git(repo, *args):
    return subprocess.check_output(['git','-C',str(repo),*args])


def load(path, name):
    spec = importlib.util.spec_from_file_location(name,path)
    require(spec is not None and spec.loader is not None, 'Cannot import '+str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def verify_source(args, scratch, report):
    folder = scratch/'scripts'; folder.mkdir()
    if args.source_export:
        report['source_mode']='EXPORTED_BLOBS_HASH_VERIFIED_NOT_LOCAL_GIT'
    else:
        repo=args.repo.resolve()
        branch=git(repo,'branch','--show-current').decode().strip()
        require(branch=='ieee-rework', 'Wrong branch: '+branch)
        git(repo,'merge-base','--is-ancestor',BASE,'HEAD')
        report['source_mode']='LOCAL_GIT_IMMUTABLE_BASE_BLOBS'
        report['branch']=branch
        report['head']=git(repo,'rev-parse','HEAD').decode().strip()
        report['working_tree_status']=git(repo,'status','--porcelain').decode().splitlines()
        for name,digest in PROTOCOLS.items():
            require(sha((repo/'protocols'/name).read_bytes())==digest,'Protocol digest mismatch: '+name)
        report['protocols_verified']=PROTOCOLS
    for name,digest in SOURCES.items():
        data=(args.source_export/'scripts'/name).read_bytes() if args.source_export else git(args.repo,'show',BASE+':scripts/'+name)
        require(sha(data)==digest,'Historical source hash mismatch: '+name)
        (folder/name).write_bytes(data)
    report['historical_base']=BASE
    report['verified_source_sha256']=SOURCES
    return tuple(load(folder/name,'p6tech_'+tag) for name,tag in zip(SOURCES,('generator','models','design')))


def harrell_strict(time,event,risk,np):
    """Earlier observed event vs strictly later observed time; score ties <= 1e-8."""
    t,e,r=(np.asarray(x) for x in (time,event,risk))
    require(t.ndim==e.ndim==r.ndim==1 and len(t)==len(e)==len(r), 'Invalid Harrell inputs')
    require(np.isfinite(t).all() and np.isfinite(r).all() and np.isin(e,[0,1]).all(), 'Invalid Harrell values')
    eligible=(e[:,None]==1)&(t[:,None]<t[None,:])
    n=int(eligible.sum())
    if not n: return None
    # float64 subtraction avoids float32 near-tie precision artifacts.
    diff=r.astype(np.float64)[:,None]-r.astype(np.float64)[None,:]
    return float(((diff>1e-8).astype(float)+0.5*(np.abs(diff)<=1e-8))[eligible].sum()/n)


def decisions(c):
    """Return forced sign and abstention action; explicit inclusive boundaries."""
    if c is None: return 'POS','M0'
    require(0<=c<=1,'Invalid training concordance')
    return ('POS' if c>=.5 else 'NEG', 'NEG' if c<=.45 else 'POS' if c>=.55 else 'M0')


def policy_tests(np):
    t=np.array([1.,2.,3.]); e=np.array([1,1,0]); r=np.array([3.,2.,1.])
    require(harrell_strict(t,e,r,np)==1.,'Risk direction')
    require(harrell_strict(t,e,-r,np)==0.,'Sign reversal')
    require(harrell_strict(t,e,np.ones(3),np)==.5,'Score ties')
    require(harrell_strict(t,np.zeros(3),r,np) is None,'No comparable pair')
    require(harrell_strict(np.ones(3),e,r,np) is None,'Equal observed time exclusion')
    require(harrell_strict(t,e,np.array([1e-10,0.,0.]),np)==.5,'Near score ties')
    for c,want in [(None,('POS','M0')),(.45,('NEG','NEG')),(.450001,('NEG','M0')),(.5,('POS','M0')),(.549999,('POS','M0')),(.55,('POS','POS'))]:
        require(decisions(c)==want,'Decision boundary')
    return 'PASS_12_POLICY_CASES'


@dataclass(frozen=True)
class TrainingOnly:
    X_source: object
    source_time: object
    source_event: object
    X_target_train: object
    target_train_time: object
    target_train_event: object
    mapping_index: object


def training_only(d):
    return TrainingOnly(**{k:d[k].copy() for k in TrainingOnly.__dataclass_fields__})


def check_generator(d, events, regime, np):
    for k,v in d.items():
        a=np.asarray(v)
        require(a.dtype.kind in 'biufc' and np.isfinite(a).all(),'Nonfinite/non-numeric generator array: '+k)
    n={10:17,29:48,40:67}[events]
    for x,t,e,nn,ne in [('X_source','source_time','source_event',186,124),('X_target_train','target_train_time','target_train_event',n,events),('X_target_test','target_test_time','target_test_event',500,300)]:
        require(d[x].shape==(nn,50) and d[t].shape==(nn,) and d[e].shape==(nn,), 'Shape: '+x)
        require((d[t]>0).all() and np.isin(d[e],[0,1]).all() and int(d[e].sum())==ne,'Time/event: '+x)
    require(np.array_equal(d['mapping_index'],np.arange(50)), 'Nonidentity mapping')
    require(int(d['causal_mask'].sum())==10,'Causal mask count')
    bs=d['beta_source']; bt=d['beta_target']; causal=d['causal_mask'].astype(bool)
    require(np.all(bs[~causal]==0) and np.all(bt[~causal]==0),'Noncausal effect')
    require(int(d['transportable_mask'].sum())=={'R0':50,'R2':25,'R4':0,'R5':0}[regime],'Transportability count')
    if regime=='R0': require((bs[causal]*bt[causal]>0).all(),'R0 orientation')
    if regime=='R4': require(int((bs*bt<0).sum())==5 and int((bt!=0).sum())==5,'R4 orientation')
    if regime=='R5': require((bs[causal]*bt[causal]<0).all(),'R5 orientation')
    return { 'generator_invariants':'PASS', 'target_train_n':n, 'target_train_events':events,
             'train_time_ties_source':int(len(d['source_time'])-len(np.unique(d['source_time']))),
             'train_time_ties_target':int(n-len(np.unique(d['target_train_time']))) }


def fit(c, tr:TrainingOnly, seed, np, torch):
    """No test X, times/events, truth, or prior in interface. R=1 by design candidate."""
    device=torch.device('cpu')
    def tensor(x, dtype=torch.float32): return torch.as_tensor(x,dtype=dtype,device=device).unsqueeze(0)
    xs,ts,es=tensor(tr.X_source),tensor(tr.source_time),tensor(tr.source_event)
    xt,tt,et=tensor(tr.X_target_train),tensor(tr.target_train_time),tensor(tr.target_train_event)
    xs,_,_,_=c.standardize_train_test(xs)
    xt,_,mu,sd=c.standardize_train_test(xt)
    mp=c.build_mapping_matrix(tensor(tr.mapping_index,torch.long),50)
    xa=c.align_target_to_source(xt,mp)
    beta,loss0=c.train_linear_cox(xt,tt,et,center=None,alpha=c.TARGET_B0_ALPHA,epochs=c.LINEAR_EPOCHS_TARGET,lr=c.LINEAR_LR_TARGET,init_seed=seed+20)
    model,losss=c.train_source_mlp(xs,ts,es,epochs=c.SOURCE_MLP_EPOCHS,lr=c.SOURCE_MLP_LR,weight_decay=c.SOURCE_MLP_WEIGHT_DECAY,init_seed=seed+100)
    c.freeze_module(model)
    old={k:v.detach().clone() for k,v in model.state_dict().items()}
    with torch.no_grad():
        pos=model(xa).cpu().numpy()[0].copy()
    sign,abst=decisions(harrell_strict(tr.target_train_time,tr.target_train_event,pos,np))
    head,loss2=c.train_A1_head(model,xa,tt,et)
    require(all(torch.equal(v,model.state_dict()[k]) for k,v in old.items()),'Source network mutated during head retargeting')
    require(all(not p.requires_grad for p in model.parameters()),'Source not frozen')
    require(all(np.isfinite(x).all() for x in (loss0,losss,loss2,pos)), 'Nonfinite training output')
    require(all(torch.isfinite(x).all() for x in (beta,head,mu,sd,mp,*model.state_dict().values())), 'Nonfinite model state')
    return dict(beta=beta,model=model,head=head,mu=mu,sd=sd,mp=mp,sign=sign,abst=abst)


def fitted_digest(state, np):
    h=hashlib.sha256()
    for k in ('beta','head','mu','sd','mp'):
        h.update(k.encode()); h.update(state[k].detach().cpu().numpy().tobytes())
    for k,v in sorted(state['model'].state_dict().items()):
        h.update(k.encode()); h.update(v.detach().cpu().numpy().tobytes())
    for k in ('sign','abst'): h.update(state[k].encode())
    return h.hexdigest()


def predict(c, state, X, np, torch):
    """Only frozen fit and test X enter inference. No held-out outcomes."""
    with torch.no_grad():
        x=(torch.as_tensor(X,dtype=torch.float32).unsqueeze(0)-state['mu'])/state['sd']
        xa=c.align_target_to_source(x,state['mp'])
        m0=torch.einsum('rnp,rp->rn',x,state['beta']).numpy()[0].copy()
        p=state['model'](xa).numpy()[0].copy(); n=-p
        m2=c.predict_A1(state['model'],state['head'],xa).numpy()[0].copy()
    score={'M0_HIST_B0':m0,'M1_POS':p,'M1_NEG':n,
           'M1_TRAIN_SIGN':p if state['sign']=='POS' else n,
           'M1_TRAIN_SIGN_ABSTAIN':m0 if state['abst']=='M0' else p if state['abst']=='POS' else n,
           'M2_HIST_A1':m2}
    require(tuple(score)==METHODS and all(v.shape==(len(X),) and np.isfinite(v).all() for v in score.values()),'Invalid predictions')
    require(np.array_equal(score['M1_NEG'],-score['M1_POS']),'Negation identity')
    return score


def execute(args, report):
    import numpy as np
    import pandas as pd
    import torch
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    report['environment']={'platform':platform.platform(),'architecture':platform.machine(),'python':sys.version,'packages':dict(sorted((d.metadata['Name'],d.version) for d in metadata.distributions() if d.metadata.get('Name'))),'torch_threads':torch.get_num_threads(),'torch_interop_threads':torch.get_num_interop_threads(),'torch_device':'cpu','deterministic_algorithms':torch.are_deterministic_algorithms_enabled(),'numpy':np.__version__,'pandas':pd.__version__,'torch':torch.__version__}
    report['policy_unit_tests']=policy_tests(np)
    with tempfile.TemporaryDirectory(prefix='P6_06B_SIM_TECH_') as scratch:
        b,c,e=verify_source(args,Path(scratch),report)
        require(e.EVENT_BUDGETS==[10,29,40] and e.PRIMARY_EVENT_BUDGET==29 and e.REPLICATES_PER_CELL==500 and e.TARGET_TEST_N==500, 'Historical design changed')
        require([r[0][:2] for r in e.REGIMES]==['R0','R2','R4','R5'], 'Regime order')
        require(e.COVARIANCE_SHIFT[1]==0 and e.CENSORING[1]==.4 and e.MAPPING_ERROR[1]==0 and e.PRIOR_STATE=='P0_CORRECT','Historical nuisance axes')
        report['cells']=[]
        for i,(events,reg) in enumerate((ev,r) for ev in e.EVENT_BUDGETS for r in e.REGIMES):
            name,frac,ret,flip=reg
            scenario={'target_events':events,'transferable_fraction':frac,'effect_concordance':ret,'sign_flip_fraction':flip,'covariance_shift_strength':e.COVARIANCE_SHIFT[1],'target_censor_fraction':e.CENSORING[1],'mapping_error_fraction':e.MAPPING_ERROR[1],'source_prior_state':e.PRIOR_STATE}
            data_seed=TECH_DATA_BASE+i; model_seed=TECH_MODEL_BASE+1000*i
            row={'cell_id':f'TECH06_{i:03d}','regime':name,'scenario':scenario,'data_seed':data_seed,'model_seed_base':model_seed,'model_seeds':{'M0':model_seed+20,'source_MLP':model_seed+100},'status':'HOLD'}
            report['cells'].append(row)
            d=b.generate_full_replicate(data_seed,scenario,target_test_n=500)
            row.update(check_generator(d,events,name[:2],np))
            tr=training_only(d); state=fit(c,tr,model_seed,np,torch); before=fitted_digest(state,np)
            pred=predict(c,state,d['X_target_test'],np,torch)
            require(fitted_digest(state,np)==before,'Prediction mutated fit')
            # One independent deterministic replay, with all forbidden arrays replaced/removed.
            if i==0:
                changed={k:(v.copy() if isinstance(v,np.ndarray) else v) for k,v in d.items()}
                changed['X_target_test']=np.zeros_like(d['X_target_test'])
                changed['target_test_time']=np.full_like(d['target_test_time'],123)
                changed['target_test_event']=1-d['target_test_event']
                for k in list(changed):
                    if k not in TrainingOnly.__dataclass_fields__ and k!='X_target_test': del changed[k]
                replay=fit(c,training_only(changed),model_seed,np,torch)
                require(fitted_digest(replay,np)==before,'Training replay/isolation mismatch')
                # Changed test X may change predictions, never the fitted state.
                predict(c,replay,changed['X_target_test'],np,torch)
                require(fitted_digest(replay,np)==before,'Changed test X mutated fit')
                report['deterministic_replay_and_forbidden_input_isolation']='PASS'
            row.update({'status':'PASS','fit_finite':True,'prediction_shapes_finite':True,'source_frozen':True,'negation_identity':True,'test_predictions_exported':False})
            print(f"{row['cell_id']} {events} {name[:2]} PASS_TECH_ONLY",flush=True)
            del d,tr,state,pred
        require(len(report['cells'])==12 and all(r['status']=='PASS' for r in report['cells']),'Incomplete technical grid')
    report['status']='PASS_06B_SIM_TECH_PREFLIGHT_ONLY_HOLD_SCIENTIFIC_FITS'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo',type=Path,default=Path.home()/'Documents/paper6_cross_species_osteosarcoma')
    parser.add_argument('--out-root',type=Path,default=Path.home()/'P6_NEW_BENCHMARK_RUNS')
    parser.add_argument('--source-export',type=Path,help='Test-only: exported historical_source folder; does not verify local git/protocols')
    args=parser.parse_args()
    args.out_root.mkdir(parents=True,exist_ok=True)
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    out=Path(tempfile.mkdtemp(prefix=f'{PREFIX}_{stamp}_',dir=args.out_root))
    report={'status':'HOLD_06B_SIM_TECH_PREFLIGHT','stage':'TECHNICAL_ONLY','scientific_fits_authorized':False,'scientific_seed_count_used':0,'heldout_metrics_computed':False,'heldout_predictions_exported':False,'clinical_data_read':False,'historical_main_called':False,'source_reuse':'05b + 05c functions; R=1 CPU optimization differs from historical batched RNG and shared clipping','metric_gate':'HOLD_UNO_REFERENCE_SUPPORT_TIES_AND_ANALYSIS_LOCK','protocol_status':'DRAFT_NOT_FROZEN','script_sha256':sha(Path(__file__).read_bytes()),'started_utc':datetime.now(timezone.utc).isoformat()}
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter('always',RuntimeWarning)
        try:
            execute(args,report)
        except Exception as exc:
            report['error']=repr(exc)
            (out/'ERROR.txt').write_text(traceback.format_exc())
            print('HOLD:',repr(exc),file=sys.stderr)
    report['warning_counts']=dict(Counter(str(w.message) for w in seen))
    # Preserve message and original source basename/line, no generated values.
    json_write(out/'WARNINGS.json',[{'message':str(w.message),'category':w.category.__name__,'file':Path(w.filename).name,'line':w.lineno} for w in seen])
    report['completed_utc']=datetime.now(timezone.utc).isoformat()
    json_write(out/'SUMMARY.json',report)
    (out/'P6_06B_SIM_TECH_PREFLIGHT_r01.py').write_bytes(Path(__file__).read_bytes())
    files=sorted(p for p in out.iterdir() if p.is_file())
    (out/'SHA256SUMS.txt').write_text(''.join(f'{sha(p.read_bytes())}  {p.name}\n' for p in files))
    archive=out/(out.name+'_review.zip')
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for p in files+[out/'SHA256SUMS.txt']: z.write(p,p.name)
    with zipfile.ZipFile(archive) as z: require(z.testzip() is None,'ZIP integrity failure')
    print(report['status']); print('REVIEW_ZIP:',archive)
    return 0 if report['status'].startswith('PASS_') else 1


if __name__=='__main__':
    sys.exit(main())
