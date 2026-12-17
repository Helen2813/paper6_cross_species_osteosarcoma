"""R15 synthetic lognormal AFT with independent lognormal censoring."""
import numpy as np
from scipy.special import ndtri
import registry
ROOT=150681571
MU=float(np.sqrt(2)*ndtri(32/58))
def cohort(stream,index,strength=.65):
    rng=np.random.default_rng([ROOT,stream,index])
    while True:
        z,a,b=rng.normal(size=(3,58))
        failure=-strength*z+np.sqrt(1-strength**2)*a
        censor=MU+b
        e=(failure<=censor).astype(int)
        if e.sum()==32:break
    return z,np.exp(np.minimum(failure,censor)),e
def plans(e):
    n=tuple('SIM%03d'%i for i in range(58))
    rows=[dict(donor=x,event=int(y),clean=True) for x,y in zip(n,e)]
    return n,[q for q in registry.au_plan(rows,'PDAC_58') if q['budget']==20]
def generate(scenario,index):
    stream,strength,la,lb={'aligned':(11,.65,.8,.75),'null':(12,0,.8,.75),
        'weak':(13,.3,.8,.75),'reversed':(14,.65,.8,-.75)}[scenario]
    z,t,e=cohort(stream,index,strength)
    n,plan=plans(e)
    rng=np.random.default_rng([ROOT,stream+100,index])
    p=15034
    g=tuple('G%05d'%j for j in range(p))
    a=rng.normal(size=(58,p))
    rho=np.linspace(0,.8,p)
    b=rho*a+np.sqrt(1-rho*rho)*rng.normal(size=a.shape)
    for mat,l in ((a,la),(b,lb)):
        mat[:,:128]=l*z[:,None]+np.sqrt(1-l*l)*rng.normal(size=(58,128))
    return (a,b,t,e,n,g),plan,strength,(lb,la)
