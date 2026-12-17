"""Verify an archived R14 bank in a fresh process without fitting."""
from pathlib import Path
import sys,json,tempfile,zipfile,hashlib
import evaluate as ev,capture as c
from p6_clinical_core import require
D=Path(__file__).resolve().parent
if __name__=='__main__':
    require(sys.argv[1:] in ([],['--reference']),'ARGS')
    official=bool(sys.argv[1:])
    for profile in ['primary','control','tiny']:
        root=D/'runs'
        digest=(root/(profile+'.sha256')).read_text().strip()
        report=ev.evaluate(root/profile,digest,official)
        earlier=json.loads((root/(profile+'.json')).read_text())
        require(report['checked']==earlier['checked'] and report['checked']>0,'COUNT')
        for u,v in zip(report['outputs'],earlier['outputs']):
            require(u['key']==v['key'] and u['support']['status']==v['support']['status'],'SUPPORT')
            require(len(u['metrics'])==len(v['metrics']),'SIZE')
            for a,b in zip(u['metrics'],v['metrics']):
                require(all(a[k]==b[k] for k in ('direction','arm','null','method','reason')),'ROW')
                require(a['uno']==b['uno'] or (None not in (a['uno'],b['uno']) and abs(a['uno']-b['uno'])<=1e-12),'VALUE')
        if official:require(report['reference_checks']==report['checked'],'REFERENCE_COUNT')
        print(profile,report['checked'],'metrics verified, external reference checks',report['reference_checks'])
