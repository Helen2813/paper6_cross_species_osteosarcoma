"""End-to-end synthetic technical check with an interrupted fit and locked replay."""
from runner import *
import tempfile
from p6_clinical_core import Hold
def run(root):
    pr='pilot'
    one=capture_all(root,pr,1);require(one['status']=='PARTIAL','HOLD_EXPECT_PARTIAL')
    try:evaluate_all(root,pr,'')
    except FileNotFoundError:pass
    else:raise RuntimeError('partial scoring allowed')
    first=next((root/'fit').glob('*.json'));old=R.sha(first)
    lock=capture_all(root,pr);h=lock['sha256']
    require(R.sha(first)==old and lock['new']==5,'HOLD_RESUME')
    again=capture_all(root,pr)
    require(again['sha256']==h and again['new']==0,'HOLD_REPLAY')
    try:evaluate_all(root,pr,'0'*64)
    except Hold:pass
    else:raise RuntimeError('bad master accepted')
    local=evaluate_all(root,pr,h)
    require(evaluate_all(root,pr,h)==local,'HOLD_METRIC_REPLAY')
    rep=R.read(root/'LOCAL_ONLY/REPORT.json')
    for k,report in rep['blocks'].items():
        block=R.read(root/'fit'/(k+'.json'))['payload']
        report['model_status']=dict(collections.Counter(r['status'] for r in block['base']['rows']))
        report['errors']=[dict(direction=r['direction'],arm=r['arm'],null_index=r['null_index'],source_error=r['source_error'],target_error=r['target_error']) for r in block['base']['rows'] if r['status']=='HOLD']
    changed=root/'fit'/first.name
    # Only mutate the disposable verification copy. Never change an original output.
    temp=Path(tempfile.mkdtemp(dir=root.parent))
    import shutil
    try:
        cp=temp/'copy';shutil.copytree(root,cp)
        (cp/'fit'/first.name).write_text('{}')
        try:evaluate_all(cp,pr,h)
        except Hold:pass
        else:raise RuntimeError('bad checkpoint accepted')
    finally:shutil.rmtree(temp)
    rep.update(resume=lock,replay=again,tamper_rejected=True,partial_evaluation_blocked=True,eval_hash=local['sha256'])
    return rep
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as td:
        d=Path(td)
        rr=run(d/'pilot')
        rr['registry']=capture_all(d/'plan','plan')
        print(json.dumps(rr,indent=2))
