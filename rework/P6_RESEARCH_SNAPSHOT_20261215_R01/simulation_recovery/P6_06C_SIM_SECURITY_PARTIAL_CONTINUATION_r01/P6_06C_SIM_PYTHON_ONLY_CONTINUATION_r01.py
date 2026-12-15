#!/usr/bin/env python3
"""Resume only independent Python model groups after security review.
Never imports the blocked adapter, invokes R, changes RTL receipts or computes metrics.
"""
from __future__ import annotations
import argparse, ast, hashlib, importlib.util, json, os, pathlib, subprocess, sys, tempfile, time
from types import SimpleNamespace
import P6_06C_SIM_PARTIAL_AUDIT_r01 as a
import P6_06C_SIM_SECURITY_CONSTANTS_r01 as C
P=pathlib.Path; HERE=P(__file__).resolve().parent
REG='PYTHON_ONLY_SECURITY_CONTINUATION_R01'
BASE='7622f715a9ec8e83961f1975ff6944e72d6eacb6'
SOURCES={'05b_materialize_known_truth_simulation_recipes.py':'22e5695eb7774d1478e05a0d771ac269831d8921eb5c7e2bcd372eee7927b516','05c_run_closed_synthetic_transfer_model_matrix.py':'0028c7965ff953b043927c14901512ead820493db5582a7b3dedbc11e42c4618','05e0_freeze_posthold_controlled_transfer_mechanism.py':'028d92ff5b3966e02eff7d8b4f1ad1a6765b9d9fc1a92f5468a1e94cf2c0ffd3'}

def git(repo,*cmd):return subprocess.check_output(['git','-C',str(repo),*cmd])
def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m

def functions(path):return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef)}
def verify_kernel(repo):
    src=repo/a.BUNDLE;k=functions(HERE/'P6_06C_SIM_PYTHON_KERNEL_r01.py')
    names=('expected_eval_arrays','original_prediction','source_only','python_group','checkpoint','verify_group','gen')
    orig=functions(src/'P6_06C_SIM_EXECUTION_CANDIDATE_r02.py');joint=functions(src/'P6_06C_SIM_JOINT_PREDICTION_PREFLIGHT_r01.py')
    a.need(all(k[n]==orig[n] for n in names) and all(k[n]==joint[n] for n in ('gate_record','validate_arrays')),'model kernel differs from frozen functions')
    return len(names)+2

def verify_package():
    p=HERE/'SHA256SUMS.txt';seen=set()
    for line in p.read_text().splitlines():
        h,n=line.split('  ',1);a.need(P(n).name==n and n not in seen and a.filehash(HERE/n)==h,'package integrity '+n);seen.add(n)
    a.need({P(__file__).name,a.NOTE,'P6_06C_SIM_PYTHON_KERNEL_r01.py','P6_06C_SIM_PARTIAL_AUDIT_r01.py','P6_06C_SIM_SECURITY_CONSTANTS_r01.py'}<=seen,'package coverage')
    return {n:a.filehash(HERE/n) for n in seen}

def models(repo,tmp):
    deps=repo/'rework';src=repo/a.BUNDLE
    # Every source is checked before import. No original 06C runner/joint/RTL module is imported.
    for k,h in C.OLD_DEPS.items():a.need(a.filehash(deps/k)==h,'old source changed '+k)
    for k in ('P6_06C_SIM_UTILITY_TECH_r01.py',):a.need(a.filehash(src/k)==C.BUNDLE_FILES[k],'utility source changed')
    grid=load(deps/'P6_06B_SIM_INTEGRATED_TECH_r01.py','partial_grid')
    old=load(deps/'P6_06B_SIM_EXECUTION_CANDIDATE_r01.py','partial_old')
    tech=load(deps/'P6_06B_SIM_TECH_PREFLIGHT_r01.py','partial_tech')
    utility=load(src/'P6_06C_SIM_UTILITY_TECH_r01.py','partial_utility')
    utility.OLD_RIDGE=grid.Breslow;grid.GRID=grid.GRID+((80,'R0',False),(150,'R0',False))
    folder=tmp/'scripts';folder.mkdir();mods=[]
    for i,(name,h) in enumerate(SOURCES.items()):
        data=git(repo,'show',BASE+':scripts/'+name);a.need(hashlib.sha256(data).hexdigest()==h,'historic source mismatch '+name);p=folder/name;p.write_bytes(data);mods.append(load(p,'partial_historical_'+str(i)))
    import P6_06C_SIM_PYTHON_KERNEL_r01 as kernel
    kernel.bind_utility(utility)
    return kernel,grid,old,tech,*mods

def register(args,f,coverage,package,approval):
    reg=args.run/REG;expected={'freeze_sha256':C.FREEZE_SHA,'package':package,'python_only':True,'R_or_RTL_allowed':False,'amendment_sha256':a.filehash(HERE/a.NOTE),'author_security_review_acknowledgement':approval,'new_heldout_metrics':False}
    if reg.exists():
        q=a.read(reg/'REGISTRATION.json');a.need(all(q.get(k)==v for k,v in expected.items()),'registration differs')
        for n,h in package.items():a.need(a.filehash(reg/n)==h,'registered source changed')
        # Prior existing checkpoint hashes must remain the same, even on resume.
        prior=a.read(reg/'INITIAL_CHECKPOINT_HASHES.json');a.need(a.filehash(reg/'INITIAL_CHECKPOINT_HASHES.json')==q['initial_checkpoint_hashes_sha256'],'initial checkpoint list changed');a.need(all(coverage[0].get(k)==v for k,v in prior.items()),'checkpoint changed since registration')
    else:
        import shutil
        tmp=P(tempfile.mkdtemp(prefix='.pending_python_only_',dir=args.run));
        for n in package:shutil.copyfile(HERE/n,tmp/n)
        a.atomic_json(tmp/'INITIAL_CHECKPOINT_HASHES.json',coverage[0]);a.atomic_json(tmp/'REGISTRATION.json',dict(expected,utc=a.utc(),initial_checkpoint_hashes_sha256=a.filehash(tmp/'INITIAL_CHECKPOINT_HASHES.json')));tmp.rename(reg)
    return reg

def fit(args):
    package=verify_package();a.need(args.confirm_python_environment_reviewed,'Python environment safety review must precede fitting; use --audit first')
    with a.locked(args.run,write=True):
        a.no_evaluation(args.run);f,rr=a.frozen_files(args.repo,args.run);cov=a.coverage(args.run,rr);a.need(verify_kernel(args.repo)==9,'kernel equality');
        for n,h in f['files'].items():a.need(hashlib.sha256(git(args.repo,'show',f['commit']+':'+n)).hexdigest()==h,'frozen Git blob changed '+n)
        git(args.repo,'merge-base','--is-ancestor',f['commit'],'HEAD')
        reg=register(args,f,cov,package,'USER_CONFIRMED_PYTHON_ENVIRONMENT_REVIEWED')
        with tempfile.TemporaryDirectory() as td:
            kernel,grid,old,tech,b,c,e=models(args.repo,P(td))
            a.need(old.record_env(old.REQ_SIM)==f['environment']['sim'],'Python simulation environment differs from freeze')
            args.old_run=P(f['old_run']);oldrows=old.validate_registry(args.old_run);old.verify_lock(args.old_run,oldrows);args.old_lock_entries=a.read(args.old_run/'PREDICTION_LOCK.json')['rows'];torch=old.init_torch();count=0
            for idx,r in enumerate(rr):
                rid=a.rowid(r);parent=args.run/'draws'/rid
                if (parent/'python').exists():kernel.verify_group(parent/'python',r,'python');count+=1
                else:
                    with old.warning_counts() as wc:d=kernel.gen(grid,b,e,r)
                    digest=old.hash_arrays(d)
                    for g in ('rtl','lgd','potl'):
                        if (parent/g).exists():a.need(a.read(parent/g/'RECEIPT.json')['metadata']['generator_digest']==digest,'replayed data changed')
                    ad=args.run/'attempts'/rid/'python';ad.mkdir(parents=True,exist_ok=True);attempt=P(tempfile.mkdtemp(prefix='attempt_',dir=ad));a.atomic_json(attempt/'START.json',{'row':r,'group':'python','utc':a.utc()});st=time.monotonic()
                    try:
                        with old.warning_counts() as w:pred,rec,meta,outcomes=kernel.python_group(args,grid,old,tech,c,d,r,torch)
                        meta.update(generator_digest=digest,warnings=old.warn_rows(w),generator_warnings=old.warn_rows(wc),attempt=str(attempt.relative_to(args.run)),seconds=time.monotonic()-st,security_continuation=REG)
                        kernel.checkpoint(parent,r,'python',pred,rec,meta,outcomes);a.atomic_json(attempt/'FINISH.json',{'status':'COMMITTED','utc':a.utc()});count+=1
                    except BaseException as exc:
                        if not (attempt/'FINISH.json').exists():a.atomic_json(attempt/'FINISH.json',{'status':'INTERRUPTED_OR_UNCLASSIFIED_HOLD','error':repr(exc),'utc':a.utc()})
                        raise
                if (idx+1)%25==0 or idx+1==len(rr):print('PYTHON_GROUPS_RECORDED:',count,'/ 5000',flush=True)
        final=a.coverage(args.run,rr);a.need(final[1].get('python')==5000,'python coverage incomplete');a.need(all(final[0].get(k)==v for k,v in cov[0].items()),'existing checkpoint changed')
        a.package(args.run,f,*final);print('PASS_PYTHON_ONLY_RECORDED_NO_METRICS',flush=True)
    return 0

def main():
    ap=argparse.ArgumentParser(description=__doc__);g=ap.add_mutually_exclusive_group(required=True);g.add_argument('--audit',action='store_true');g.add_argument('--fit-python',action='store_true');ap.add_argument('--confirm-python-environment-reviewed',action='store_true');ap.add_argument('--repo',type=P,default=a.REPO);ap.add_argument('--run',type=P,default=a.RUN);args=ap.parse_args()
    if args.audit:
        verify_package()
        with a.locked(args.run):
            a.no_evaluation(args.run);f,rr=a.frozen_files(args.repo,args.run);a.need(verify_kernel(args.repo)==9,'kernel equivalence');a.package(args.run,f,*a.coverage(args.run,rr))
        return 0
    return fit(args)
if __name__=='__main__':raise SystemExit(main())
