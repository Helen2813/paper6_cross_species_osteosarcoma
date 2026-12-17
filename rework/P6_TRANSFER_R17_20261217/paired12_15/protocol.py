"""PACA-AU prefit specification. Pure aggregation of paired C values, no patient reader."""
import math,statistics as st,itertools,json
from pathlib import Path
D=Path(__file__).resolve().parent
SPEC=json.loads((D/'design.json').read_text())
DIRS=SPEC['directions']
def need(v,reason):
    if not v:raise ValueError(reason)
def sign(lo,hi):
    if lo>1e-12:return 1
    if hi< -1e-12:return -1
    return 0
def summary(rows,arm,controls):
    # Manski-type worst-case bounds. Observed comparators remain fixed when others fail.
    def strip(rr):
        n=len(rr);v=[x[0] for x in rr if x[0] is not None]
        return dict(planned=n,paired=len(v),available_mean=st.mean(v) if v else None,
                    full_mean=st.mean(v) if len(v)==n else None,
                    bounds=[st.mean(x[i] for x in rr) for i in (1,2)])
    cells={}
    for k,row in rows.items():
        a=row['uno'][arm];b=[row['uno'][x] for x in controls]
        delta=a-st.mean(b) if a is not None and None not in b else None
        L=(0 if a is None else a)-st.mean(1 if x is None else x for x in b)
        H=(1 if a is None else a)-st.mean(0 if x is None else x for x in b)
        cells[k]=(delta,L,H)
    bydir={d:strip([x for k,x in cells.items() if k[2]==d]) for d in DIRS}
    reps=[strip([x for k,x in cells.items() if k[0]==i]) for i in range(10)]
    leave=[strip([x for k,x in cells.items() if k[0]!=i]) for i in range(10)]
    total=strip(list(cells.values()))
    # A direction label requires both directions plus stability to omitting one repeat.
    markers={sign(*x['bounds']) for x in [total,*bydir.values(),*leave]}
    complete=total['full_mean'] is not None
    label=('POSITIVE' if markers=={1} else 'NEGATIVE' if markers=={-1} else 'INCONCLUSIVE')
    if not complete:label='NOT_EVALUABLE'
    return dict(main=total,directions=bydir,repetitions=reps,leave_one_repeat_out=leave,
                descriptive_direction=label,bounds_direction=sign(*total['bounds']))
def aggregate(records):
    """Primary slice only. Inputs are anonymized paired summaries after upstream verification."""
    roster=set(itertools.product(range(10),range(5),DIRS));rows={};bindings={}
    for row in records:
        need(all(row[k]==v for k,v in SPEC['primary_slice'].items()),'SLICE')
        k=row['rep'],row['fold'],row['direction']
        need(type(k[0]) is int and type(k[1]) is int and k in roster and k not in rows,'ROSTER')
        need(row['allocated'] is True,'ALLOCATION')
        need(set(row['uno'])==set(SPEC['arms'])==set(row['reasons']),'ARMS')
        for a,x in row['uno'].items():
            reason=row['reasons'][a]
            if x is None:need(type(reason)==str and bool(reason.strip()),'REASON')
            else:need(type(x) in (float,int) and math.isfinite(x) and 0<=x<=1 and reason is None,'METRIC')
        for field in ('fold_binding','support_binding','feature_binding'):
            h=row[field]
            need(isinstance(h,str) and len(h)==64 and set(h)<=set('0123456789abcdef'),'DIGEST')
            need(bindings.setdefault((k[:2],field),h)==h,'DIRECTION_MISMATCH')
        rows[k]=row
    need(set(rows)==roster,'INCOMPLETE')
    return {c:summary(rows,v[0],v[1:]) for c,v in SPEC['comparisons'].items()}
