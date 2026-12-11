#!/usr/bin/env python3
"""Paper 6 06C author comparator smoke only; no scientific seeds or test outcomes.
Run from the existing simulation venv. Vendor files remain outside Git.
"""
import argparse, hashlib, importlib.util, json, os, pathlib, shutil, subprocess
import sys, tempfile, time, traceback, warnings, zipfile
from datetime import datetime, timezone
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k]="1"
sys.dont_write_bytecode=True
import numpy as np
P=pathlib.Path
HOME=P.home()
PREFIX="P6_06C_SIM_COMPARATOR_SMOKE"
ROOT=HOME/"P6_NEW_BENCHMARK_RUNS"
ARCHIVE="P6_06C_SIM_COMPARATOR_SOURCE_INTAKE_20261210T192549Z_2j4om8yh_review.zip"
ARCHIVE_SHA="685db75e4a01f8769b90a00979eea1c42624425cfee3d6cacd2338c33189d2a6"
BASE="7622f715a9ec8e83961f1975ff6944e72d6eacb6"
FROZEN="0a1a6e0fe458a15dedc6f88024b336e4d2bc667d"
DEP="P6_06B_SIM_INTEGRATED_TECH_r01.py"
DEP_SHA="b2538c4dae1c79b0fbf3d5baa90811fa8507179b8e442223c553b4e91a281153"
SOURCES={
"05b_materialize_known_truth_simulation_recipes.py":"22e5695eb7774d1478e05a0d771ac269831d8921eb5c7e2bcd372eee7927b516",
"05e0_freeze_posthold_controlled_transfer_mechanism.py":"028d92ff5b3966e02eff7d8b4f1ad1a6765b9d9fc1a92f5468a1e94cf2c0ffd3"}
COMMITS={"CoxRTL":"ab44ed98f8236117d8088400112b3be77483046a","CoxTL_LGD":"cb2b95b80eda0a2fcc1ba3349a3e03158d42e11a","POTL":"ab9da45d27e5ca37d3445a782ef3d77a67e34d88"}
VENDOR={
"CoxRTL":["9_density_opt.R","5_calculate_weights.R","7_transfer_learning.R"],
"CoxTL_LGD":["R/density_opt.R","R/run_CoxTL.R"],
"POTL":["application/EM.cpp","application/gaulag.hpp","application/internal.hpp","application/metric.hpp"]}
def require(x,msg):
    if not bool(x): raise RuntimeError(msg)
def sha(b):return hashlib.sha256(b).hexdigest()
def write(p,d):p.write_text(json.dumps(d,indent=2,sort_keys=True,allow_nan=False)+"\n",encoding="utf-8")
def git(repo,*a):return subprocess.check_output(["git","-C",str(repo),*a])
def load(p,n):
    spec=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(spec);sys.modules[n]=m;spec.loader.exec_module(m);return m
def archive_path(path):
    if path: return P(path)
    candidates=sorted(ROOT.rglob(ARCHIVE))+sorted((HOME/"Downloads").glob(ARCHIVE+"*"))
    for p in candidates:
        if p.is_file() and sha(p.read_bytes())==ARCHIVE_SHA:return p
    raise RuntimeError("Exact verified source intake ZIP not found; pass --intake PATH")
def vendor_capture(archive,dest):
    require(sha(archive.read_bytes())==ARCHIVE_SHA,"intake archive SHA mismatch")
    with zipfile.ZipFile(archive) as z:
        require(z.testzip() is None,"intake CRC failure")
        names=z.namelist();require(len(names)==len(set(names)),"duplicate ZIP names")
        manifest={}
        for ln in z.read("SHA256SUMS.txt").decode().splitlines():
            h,n=ln.split("  ",1);require(n not in manifest,"duplicate manifest");manifest[n]=h
        require(set(manifest)==set(names)-{"SHA256SUMS.txt"},"manifest coverage")
        require(all(sha(z.read(n))==h for n,h in manifest.items()),"intake manifest SHA")
        report=json.loads(z.read("REPORT.json"))
        copied={}
        for method,paths in VENDOR.items():
            require(report["methods"][method]["commit"]==COMMITS[method],"vendor commit mismatch")
            inv={a["path"]:a for a in json.loads(z.read(method+"/INVENTORY.json"))}
            for name in paths:
                a=inv[name]; require(a["status"]=="CAPTURED","missing source")
                n=method+"/source/"+name;b=z.read(n)
                require(sha(b)==a["sha256"] and hashlib.sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest()==a["git_object"],"git blob mismatch")
                p=dest/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b);copied[n]=sha(b)
        return copied
def historical(repo,folder,source_export=None,deps=None):
    dep=(deps or repo/"rework")/DEP
    require(sha(dep.read_bytes())==DEP_SHA,"integrated dependency changed")
    m=load(dep,"p6_comparator_grid")
    m.GRID=m.GRID+((80,"R0",False),(150,"R0",False))
    folder.mkdir()
    modules=[]
    for i,(n,h) in enumerate(SOURCES.items()):
        b=(source_export/"scripts"/n).read_bytes() if source_export else git(repo,"show",BASE+":scripts/"+n)
        require(sha(b)==h,"historical source SHA mismatch "+n)
        f=folder/n;f.write_bytes(b);modules.append(load(f,"p6_comparator_historical_"+str(i)))
    return m,*modules
def csv_inputs(d,folder):
    folder.mkdir()
    features=",".join("X%02d"%(j+1) for j in range(50))
    for name,key in [("source","source"),("target_train","target_train")]:
        a=np.column_stack([d["X_"+key],d[key+"_time"],d[key+"_event"]])
        np.savetxt(folder/(name+".csv"),a,delimiter=",",header=features+",time,status",comments="",fmt="%.17g")
    np.savetxt(folder/"technical_eval_X_only.csv",d["X_target_test"],delimiter=",",header=features,comments="",fmt="%.17g")
    require(sorted(p.name for p in folder.iterdir())==["source.csv","target_train.csv","technical_eval_X_only.csv"],"input firewall")
def package(out):
    files=sorted(p for p in out.rglob("*") if p.is_file() and p.name!="SHA256SUMS.txt" and not p.name.endswith("_review.zip"))
    (out/"SHA256SUMS.txt").write_text("".join(sha(p.read_bytes())+"  "+str(p.relative_to(out))+"\n" for p in files))
    dest=out/(out.name+"_review.zip")
    with zipfile.ZipFile(dest,"x",zipfile.ZIP_DEFLATED) as z:
        for p in files+[out/"SHA256SUMS.txt"]:z.write(p,str(p.relative_to(out)))
    with zipfile.ZipFile(dest) as z:require(z.testzip() is None,"review CRC")
    return dest
def selftest(args):
    with tempfile.TemporaryDirectory() as td:
        t=P(td); c=vendor_capture(archive_path(args.intake),t/"vendor")
        require(len(c)==9,"vendor file count")
        if args.source_export:
            m,b,e=historical(args.repo,t/"scripts",args.source_export,args.deps)
            for i in (0,5,18,19):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore",RuntimeWarning)
                    d=m.generate(b,e,i,1501000000+i,1521000000+100*i+3);m.validate_generated(d,i)
                inp=t/("input"+str(i));csv_inputs(d,inp)
                require(np.loadtxt(inp/"technical_eval_X_only.csv",delimiter=",",skiprows=1).shape==(500,50),"test X shape")
        print("PASS_SOURCE_HASH_AND_INPUT_EXPORT_SELFTEST")
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--repo",type=P,default=HOME/"Documents/paper6_cross_species_osteosarcoma")
    ap.add_argument("--intake",type=P)
    ap.add_argument("--self-test",action="store_true")
    ap.add_argument("--source-export",type=P,help="historical source archive extracted; self-test only")
    ap.add_argument("--deps",type=P,help="historical dependencies; self-test only")
    args=ap.parse_args()
    if args.self_test:return selftest(args)
    require(args.source_export is None and args.deps is None,"alternate source paths restricted to self-test")
    require(shutil.which("Rscript") is not None,"Rscript missing")
    require(git(args.repo,"branch","--show-current").decode().strip()=="main","expected main")
    git(args.repo,"merge-base","--is-ancestor",FROZEN,"HEAD")
    runner=P(__file__).resolve();rscript=runner.with_name("P6_06C_SIM_COMPARATOR_SMOKE_r01.R")
    require(rscript.is_file(),"R harness missing")
    require(sha(rscript.read_bytes())==R_HARNESS_SHA,"R harness SHA mismatch")
    ROOT.mkdir(exist_ok=True);out=P(tempfile.mkdtemp(prefix=PREFIX+"_"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"_",
                                                        dir=ROOT))
    shutil.copyfile(runner,out/runner.name);shutil.copyfile(rscript,out/rscript.name)
    rep={"stage":"AUTHOR_COMPARATOR_SMOKE_ONLY","status":"HOLD","scientific_seeds_used":0,"held_out_outcomes_passed_to_R":False,
         "scientific_metrics_exported":False,"main_head":git(args.repo,"rev-parse","HEAD").decode().strip(),
         "source_commits":COMMITS,"source_intake_sha256":ARCHIVE_SHA,
         "POTL":"Application EM core, fixed xi=1, r=0, N=20; not tuned; not comparable scientific method yet",
         "CoxRTL":"Unchanged author functions; target-training reference vs held-out X reference; naive unweighted comparator separate",
         "input_transform":"Proposed common target-train scaling, not yet frozen",
         "rows":[]}
    try:
        with tempfile.TemporaryDirectory(prefix="p6_vendor_smoke_") as td:
            t=P(td);v=t/"vendor";rep["vendor_files"]=vendor_capture(archive_path(args.intake),v)
            m,b,e=historical(args.repo,t/"scripts")
            cache=t/"rcpp_cache";cache.mkdir()
            env=dict(os.environ)
            default_lib=HOME/"Documents/P6_R_LIBS_4_6"
            extra_lib=HOME/"Documents/P6_R_LIBS_06C"
            env["R_LIBS_USER"]=os.pathsep.join(str(x) for x in [extra_lib,default_lib] if x.exists())
            rep["r_libs_user"]=env["R_LIBS_USER"]
            require(len(m.GRID)==20,"grid mismatch")
            for i,(events,reg,null) in enumerate(m.GRID):
                with warnings.catch_warnings(record=True) as ww:
                    warnings.simplefilter("always",RuntimeWarning)
                    d=m.generate(b,e,i,1501000000+i,1521000000+100*i+3);m.validate_generated(d,i)
                inp=t/("cell%02d"%i);csv_inputs(d,inp);del d
                methods=["CoxRTL_IND","CoxRTL_TRANS","CoxRTL_NAIVE","CoxTL_LGD"]
                # Limited fixed-xi POTL smoke: one low-dimensional control and
                # representative 10/29/80/150-event P=50 cases; not full tuning.
                if i in (1,5,18,19):methods.append("POTL_FIXED_XI_P50")
                if i==19:methods.append("POTL_FIXED_XI_P2")
                for j,method in enumerate(methods):
                    key="TECH06C_%03d_%s"%(i,method)
                    result=out/(key+".json");log=out/(key+".log")
                    # Same seed across three CoxRTL variants, not across methods.
                    seed=1542000000+100*i+(0 if method.startswith("CoxRTL") else (1 if method=="CoxTL_LGD" else 2))
                    start=time.monotonic()
                    row={"cell":i,"events":events,"regime":"NULL_SOURCE_R2" if null else reg,"method":method,"seed":seed,
                         "generator_warning_count":len(ww),"status":"HOLD"}
                    with log.open("wb") as f:
                        try:
                            proc=subprocess.run(["Rscript","--vanilla",str(rscript),str(v),str(inp),method,str(seed),str(result),str(cache)],
                                                env=env,stdout=f,stderr=subprocess.STDOUT,
                                                timeout=300 if method.startswith("POTL") else 180)
                            row["returncode"]=proc.returncode
                            if proc.returncode==0 and result.exists():
                                r=json.loads(result.read_text());row.update(r)
                                if row["status"]=="FINITE_OUTPUT_TECHNICAL_ONLY":
                                    txt=log.read_text(errors="replace")
                                    if method.startswith("POTL") and ("Nonconvergence" in txt or "failed due to singular" in txt):
                                        row["status"]="HOLD_AUTHOR_REPORTED_NONCONVERGENCE"
                                    if row.get("constant_prediction"):row["status"]="FINITE_CONSTANT_PREDICTION_REVIEW"
                            else:row["error"]="R process failed; see log"
                        except subprocess.TimeoutExpired:
                            row["status"]="HOLD_TIMEOUT"
                    row["wall_seconds"]=time.monotonic()-start
                    rep["rows"].append(row)
                    print(key,row["status"],flush=True)
                    write(out/"REPORT.json",rep)
                shutil.rmtree(inp)
            require(len(rep["rows"])==85,"incomplete smoke matrix")
            rep["status"]="SMOKE_COMPLETE_REVIEW_REQUIRED_HOLD_SCIENTIFIC_FITS"
    except Exception:
        rep["status"]="HOLD_SMOKE_INTERRUPTED"
        rep["error"]=traceback.format_exc()
        print(rep["error"],file=sys.stderr)
    write(out/"REPORT.json",rep)
    dest=package(out)
    print(rep["status"])
    print("REVIEW_ZIP:",dest)
    if sys.platform=="darwin":subprocess.run(["open","-R",str(dest)],check=False)
R_HARNESS_SHA="811a333db8e93ad797b763b291f331d10eb7e765a9ee80209458fd7ee19f82af"
if __name__=="__main__":main()
