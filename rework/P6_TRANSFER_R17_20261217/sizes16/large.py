import design as d,sys,hashlib,os,json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
def batch(job):
    n,start,folder=job
    path=folder/f'n{n}_i{start}.npz'
    if not path.exists():
        rows=[d.one((n,i)) for i in range(start,start+100)]
        temp=folder/(path.name+'.'+str(os.getpid())+'.part')
        with temp.open('xb') as f:np.savez_compressed(f,delta=np.stack([v[0] for v in rows]),sign=np.stack([v[1] for v in rows]).astype('i1'),qc=np.stack([v[2] for v in rows]).astype('i4'))
        os.link(temp,path)
        temp.unlink()
    return path.name,hashlib.sha256(path.read_bytes()).hexdigest()
if __name__=='__main__':
    folder=Path(sys.argv[1])
    folder.mkdir(exist_ok=True)
    if (folder/'lock.json').exists():raise FileExistsError('locked')
    spec={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in ['kernel.cpp','run.py','design.py','registry.py','truth.py','worlds.py','kernel.so']}
    file=folder/'plan.json'
    if not file.exists():file.write_text(json.dumps(spec))
    if json.loads(file.read_text())!=spec:raise ValueError('BINDING')
    with ProcessPoolExecutor(max_workers=int(sys.argv[2])) as pool:
        hashes=dict(pool.map(batch,[(n,i,folder) for i in range(0,4000,100) for n in reversed(d.SIZES)]))
    with (folder/'lock.json').open('x') as f:json.dump(dict(files=hashes,spec=spec),f,sort_keys=True)
