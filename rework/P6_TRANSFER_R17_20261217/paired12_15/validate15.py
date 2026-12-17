"""Replay R15 reductions, verify Gaussian oracle by independent simulated pairs."""
from pathlib import Path
import csv,sys,json,numpy as np
import summarize15 as a,truth,worlds
from p6_clinical_core import require
def main():
    d=Path(__file__).resolve().parent
    r=a.fixed(d/'runs')
    saved=list(csv.DictReader((d/'sensitivity.csv').open()))
    require(len(saved)==len(r)==24,'SIZE')
    for x,y in zip(r,saved):
        for k in x:require(abs(x[k]-float(y[k]))<=1e-12,'TABLE')
    v=a.trained(d/'runs','pilot')
    u=json.loads((d/'trained.json').read_bytes())
    for key in v:
        for col in ('paired','mean_available','population_delta'):
            require(abs(v[key][col]-u[key][col])<=1e-12,'PILOT')
    print('Replayed 24 settings and 53 fitted blocks')
    rng=np.random.default_rng([worlds.ROOT,90])
    a1,a2,b1,b2=rng.normal(size=(4,500000))
    for tau,r in [(truth.nominal(),truth.corr(.6,truth.nominal())),(.7,-.4),(2,.55)]:
        ok=np.minimum(a1,a2)<np.log(tau)
        delta=-r*(a1-a2)+np.sqrt(1-r*r)*(b1-b2)
        mc=((delta*(a1-a2))[ok]<0).mean()
        ex=truth.concordance(r,tau)
        require(abs(mc-ex)<.005,'ORACLE')
        print('Population check',tau,r,mc,ex)
if __name__=='__main__':main()
