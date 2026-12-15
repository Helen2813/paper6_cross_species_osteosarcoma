import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import sys,pathlib,importlib.util,copy,json,time
from types import SimpleNamespace
root=pathlib.Path(__file__).parent
sys.dont_write_bytecode=True
import numpy as np
import scipy,torch
sys.path.insert(0,str(root/'P6_06C_SIM_SECURITY_PARTIAL_CONTINUATION_r01'))
def load(path,name):
 spec=importlib.util.spec_from_file_location(name,root/path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
c=load('scripts/05c_run_closed_synthetic_transfer_model_matrix.py','historical_model'); grid=load('rework/P6_06B_SIM_INTEGRATED_TECH_r01.py','grid');old=load('rework/P6_06B_SIM_EXECUTION_CANDIDATE_r01.py','old');tech=load('rework/P6_06B_SIM_TECH_PREFLIGHT_r01.py','tech');util=load('rework/P6_06C_SIM_EXECUTION_CANDIDATE_r02/P6_06C_SIM_UTILITY_TECH_r01.py','utility');k=load('P6_06C_SIM_SECURITY_PARTIAL_CONTINUATION_r01/P6_06C_SIM_PYTHON_KERNEL_r01.py','kernel');util.OLD_RIDGE=grid.Breslow;k.bind_utility(util);old.init_torch()
results=[]
for j,ne in enumerate((10,29,150)):
 rng=np.random.default_rng(20261213001+j);n=round(ne/.6);p=50;d={}
 for part,nn,ee in [('source',186,124),('target_train',n,ne),('target_test',500,300)]:
  d['X_'+part]=rng.normal(size=(nn,p)).astype(np.float32);d[part+'_time']=rng.uniform(1,150,size=nn).astype(np.float32)
  y=np.r_[np.ones(ee,dtype=np.uint8),np.zeros(nn-ee,dtype=np.uint8)];rng.shuffle(y);d[part+'_event']=y
 d['mapping_index']=np.arange(p,dtype=np.int64)
 r={'origin':'AUDIT_SYNTHETIC','target_model_seed':str(2030000000+1000*j+20),'source_model_seed':str(2030000000+1000*j+100),'split_seed':str(2031000000+100*j+1),'permutation_seed':str(2031000000+100*j+2),'gate_seed':str(2031000000+100*j+3)}
 def go(v):return k.python_group(SimpleNamespace(),grid,old,tech,c,v,r,torch)
 def strip(a):
  if isinstance(a,dict):return {key:strip(v) for key,v in a.items() if key!='seconds'}
  if isinstance(a,list):return [strip(v) for v in a]
  return a
 def eqmeta(a,b):return strip(a['old_diagnostics'])==strip(b['old_diagnostics'])
 t0=time.monotonic();a,ar,am,_=go(d);assert len(a)==12,(ne,ar)
 dy=copy.deepcopy(d);dy['target_test_time']=dy['target_test_time'][::-1].copy();dy['target_test_event']=1-dy['target_test_event'];b,br,bm,_=go(dy)
 assert set(a)==set(b) and all(np.array_equal(a[key],b[key]) for key in a) and strip(ar)==strip(br) and eqmeta(am,bm),'outcome mutation'
 dx=copy.deepcopy(d);dx['X_target_test'][1:]=rng.normal(20,5,size=(499,p)).astype(np.float32);q,qr,qm,_=go(dx)
 assert set(q)==set(a) and strip(ar)==strip(qr) and eqmeta(am,qm),'covariate mutation changed decisions'
 err={key:float(abs(a[key][0]-q[key][0])) for key in a};assert all(np.isclose(a[key][0],q[key][0],rtol=1e-6,atol=1e-6) for key in a),'other rows changed fixed prediction'
 xt=torch.as_tensor(d['X_target_train']).unsqueeze(0);xx=torch.as_tensor(d['X_target_test']).unsqueeze(0);xz=torch.as_tensor(dx['X_target_test']).unsqueeze(0)
 z1,v1,mu1,sd1=c.standardize_train_test(xt,xx);z2,v2,mu2,sd2=c.standardize_train_test(xt,xz)
 assert all(torch.equal(p,q) for p,q in [(z1,z2),(mu1,mu2),(sd1,sd2),(v1[:,0],v2[:,0])])
 res={'events':ne,'target_n':n,'methods':len(a),'test_outcome_mutation':'PASS_BIT_EXACT_PREDICTIONS_AND_DECISIONS','other_test_X_mutation':'PASS_FIXED_ROW_AND_DECISIONS','fixed_row_max_abs_difference':max(err.values()),'preprocessing':'PASS','seconds':round(time.monotonic()-t0,2)};results.append(res);print(json.dumps(res),flush=True)
 (root/'AUDIT_FIXTURES.json').write_text(json.dumps({'status':'PASS_ARTIFICIAL_PYTHON_ISOLATION_FIXTURES_PARTIAL' if len(results)<3 else 'PASS_ARTIFICIAL_PYTHON_ISOLATION_FIXTURES','python':sys.version,'numpy':np.__version__,'scipy':scipy.__version__,'torch':torch.__version__,'cases':results,'scientific_fits':False,'heldout_metric_computed':False,'security_certification':False},indent=2)+'\n')
