"""Exploratory null calibration using separate indices. Never edits R12."""
import sensitivity as s
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows=list(pool.map(s.one,range(2000,4000),chunksize=10))
    print(s.write(Path(sys.argv[1]),dict(nominal_tau=s.NOM,grid=s.GRID,results=rows)))
