"""Exploratory extension selected after the 58–800 grid. Canonical four-digit IDs."""
from large import *
from functools import lru_cache
@lru_cache(None)
def larger_template(n,m):
    names=['SIM%04d'%i for i in range(n)]
    events=dict(zip(names,[0]*(n-m)+[1]*m))
    out=np.empty((10,n),np.int32)
    for rep in range(10):
        for k,te in enumerate(d.registry.stratified(names,events,5,d.registry.derive('PDAC_58','outer',rep))):
            out[rep,[int(x[3:]) for x in te]]=k
    return out
d.template=larger_template
d.BASE=[.5,.6]
d.DELTAS=[0.,.01,.02]
if __name__=='__main__':
    folder=Path(sys.argv[1])
    folder.mkdir(exist_ok=True)
    if (folder/'lock.json').exists():raise FileExistsError('locked')
    spec={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in ['kernel.cpp','large.py','extend.py','design.py','registry.py','truth.py','worlds.py','kernel.so']}
    file=folder/'plan.json'
    if not file.exists():file.write_text(json.dumps(spec))
    if json.loads(file.read_text())!=spec:raise ValueError('BINDING')
    with ProcessPoolExecutor(max_workers=int(sys.argv[2])) as pool:
        hashes=dict(pool.map(batch,[(n,i,folder) for i in range(0,4000,100) for n in (3200,1600)]))
    with (folder/'lock.json').open('x') as f:json.dump(dict(files=hashes,spec=spec),f,sort_keys=True)
