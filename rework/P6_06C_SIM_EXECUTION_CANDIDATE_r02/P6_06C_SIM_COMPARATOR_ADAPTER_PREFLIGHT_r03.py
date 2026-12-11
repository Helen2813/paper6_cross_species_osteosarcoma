#!/usr/bin/env python3
"""Technical-only comparator adapter readiness, no scientific fit mode.
No author sources are redistributed. Fit inputs contain source and target-training
outcomes and technical evaluation covariates only. All scientific seeds excluded.
"""
import argparse, hashlib, importlib.util, json, os, pathlib, shutil
import subprocess, sys, tempfile, time, traceback, warnings
from datetime import datetime, timezone
P=pathlib.Path; HOME=P.home(); HERE=P(__file__).resolve().parent
PREFIX="P6_06C_SIM_COMPARATOR_ADAPTER_PREFLIGHT_R03"
SUPPORT=HERE/"P6_06C_SIM_COMPARATOR_SMOKE_r01.py"
R=HERE/"P6_06C_SIM_COMPARATOR_ADAPTER_PREFLIGHT_r03.R"
SUPPORT_SHA="713543b0a3ef31891fd2b0ac70e9a8a9099ad76bd1bd8516f43a625024179b09"; R_SHA="5e898d0249bff2eade899755ee18b40da2e4e0ac1a22f407baa41ae7ddb8aba3"
DIAGNOSTICS_SHA="b733357103a99f730a8a4c240a7b39d19ffd73b99e3baab84fe0ce0be2593794"
EM_SHA="3fa5782ab303c273787f064e5f79e8900766feabd12a65e624b83400525d0b7e"
ANALYSIS_SHA="1903429f9eee8f681fbf642c47c4ebd8bd2b704eefac9210d76af453a399d49c"
CXX_ANCHOR=b"  if(!profile) {\n    if(isinv) {"
CXX_OBSERVER=b'''  // P6: observe existing convergence state only, without modifying EM.
  bool p6_converged = std::isfinite(diff) && diff <= tol && (profile || isinv);
  Rcout << "P6_EM_STATE|" << (profile ? "profile" : "fit")
        << "|" << (p6_converged ? 1 : 0) << "|" << iter << endl;
'''
def sha(data):return hashlib.sha256(data).hexdigest()
def need(ok,msg):
    if not bool(ok):raise RuntimeError(msg)
def support():
    need(sha(SUPPORT.read_bytes())==SUPPORT_SHA,"support hash")
    need(sha(R.read_bytes())==R_SHA,"R harness hash")
    spec=importlib.util.spec_from_file_location("p6_adapter_support",SUPPORT)
    m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)
    m.VENDOR["POTL"].append("application/analysis.R")
    return m
def instrument(original):
    need(sha(original)==EM_SHA,"author EM hash")
    need(original.count(CXX_ANCHOR)==1,"unique EM observer anchor")
    include=b"#include <cmath>\n"
    patched=include+original.replace(CXX_ANCHOR,CXX_OBSERVER+CXX_ANCHOR,1)
    need(patched[len(include):].replace(CXX_OBSERVER,b"",1)==original,
         "observer must be reversible")
    return patched
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--repo",type=P,default=HOME/"Documents/paper6_cross_species_osteosarcoma")
    ap.add_argument("--intake",type=P)
    ap.add_argument("--self-test",action="store_true")
    ap.add_argument("--source-export",type=P)
    ap.add_argument("--deps",type=P)
    a=ap.parse_args();m=support()
    need(a.self_test or (a.source_export is None and a.deps is None),"alternate inputs only for self-test")
    if not a.self_test:
        need(shutil.which("Rscript") is not None,"Rscript unavailable")
        need(m.git(a.repo,"branch","--show-current").decode().strip()=="main","expected main")
        m.git(a.repo,"merge-base","--is-ancestor",m.FROZEN,"HEAD")
    with tempfile.TemporaryDirectory(prefix="p6_adapters_r03_") as td:
        t=P(td);v=t/"vendor";captured=m.vendor_capture(m.archive_path(a.intake),v)
        need(len(captured)==10 and captured["POTL/source/application/analysis.R"]==ANALYSIS_SHA,"vendor file list")
        em=v/"POTL/source/application/EM.cpp"
        patched=instrument(em.read_bytes());(em.parent/"EM_observed.cpp").write_bytes(patched)
        grid,b,e=m.historical(a.repo,t/"scripts",a.source_export,a.deps)
        need(len(grid.GRID)==20,"grid")
        if a.self_test:
            for i in range(20):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore",RuntimeWarning)
                    d=grid.generate(b,e,i,1501000000+i,1521000000+100*i+3)
                    grid.validate_generated(d,i)
                inp=t/("cell%02d"%i);m.csv_inputs(d,inp)
                need(sorted(p.name for p in inp.iterdir())==["source.csv","target_train.csv","technical_eval_X_only.csv"],"input firewall")
                shutil.rmtree(inp)
            print("PASS_SOURCE_AND_OBSERVER_AND_20_TECHNICAL_INPUTS");return
        root=HOME/"P6_NEW_BENCHMARK_RUNS";root.mkdir(exist_ok=True)
        out=P(tempfile.mkdtemp(prefix=PREFIX+"_"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"_",dir=root))
        for f in (P(__file__).resolve(),SUPPORT,R):shutil.copyfile(f,out/f.name)
        report={"stage":"ADAPTER_PREFLIGHT_TECHNICAL_ONLY","status":"HOLD","planned_jobs":60,
          "technical_cells":20,"scientific_seeds_used":0,"scientific_metrics_exported":False,
          "heldout_outcomes_passed_to_R":False,"rows":[],"source_commits":m.COMMITS,
          "source_intake_sha256":m.ARCHIVE_SHA,"preceding_diagnostics_archive_sha256":DIAGNOSTICS_SHA,
          "vendor_files":captured,"POTL_observed_cpp_sha256":sha(patched),
          "main_head":m.git(a.repo,"rev-parse","HEAD").decode().strip(),
          "proposal":{"CoxRTL":"author fixed density lambda=1, ridge/ridge, lambda.min, explicit Breslow",
                      "CoxTL":"author 15 by 5 random fold CV; invalid selected candidate or final fit unavailable",
                      "POTL":"r=rs=0, N=20, full 32 xi grid, same fold RNG across candidates; reject any fit/profile EM failure; final fit uses training-only dummy validation",
                      "scope":"technical proposal, not a scientific freeze"}}
        try:
            cache=t/"rcpp_cache";cache.mkdir();env=dict(os.environ)
            env["R_LIBS_USER"]=os.pathsep.join(str(x) for x in (HOME/"Documents/P6_R_LIBS_06C",HOME/"Documents/P6_R_LIBS_4_6") if x.exists())
            report["r_libs_user"]=env["R_LIBS_USER"]
            for i,(events,reg,null) in enumerate(grid.GRID):
                with warnings.catch_warnings(record=True) as ww:
                    warnings.simplefilter("always",RuntimeWarning)
                    d=grid.generate(b,e,i,1501000000+i,1521000000+100*i+3);grid.validate_generated(d,i)
                inp=t/("cell%02d"%i);m.csv_inputs(d,inp);del d
                for offset,method in enumerate(("CoxRTL","CoxTL_LGD","POTL_FULL")):
                    seed=1542000000+100*i+offset
                    key="TECH06C_%03d_%s"%(i,method);raw=out/(key+".json");log=out/(key+".log")
                    row={"cell":i,"events":events,"regime":"NULL_SOURCE_R2" if null else reg,"method":method,
                         "seed":seed,"status":"HOLD","generator_warning_count":len(ww)}
                    st=time.monotonic()
                    with log.open("wb") as handle:
                        try:
                            proc=subprocess.run(["Rscript","--vanilla",str(R),str(v),str(inp),method,str(seed),str(raw),str(cache),str(i)],
                              env=env,stdout=handle,stderr=subprocess.STDOUT,timeout=1800 if method=="POTL_FULL" else 180)
                            row["returncode"]=proc.returncode
                            if proc.returncode==0 and raw.is_file():
                                rr=json.loads(raw.read_text());need(rr["method"]==method and rr["cell"]==i and rr["seed"]==seed,"R result identity")
                                row.update(rr)
                            else:row["error"]="R process failed; see log"
                        except subprocess.TimeoutExpired:row["status"]="HOLD_TIMEOUT"
                    row["wall_seconds"]=time.monotonic()-st
                    report["rows"].append(row);m.write(out/"REPORT.json",report)
                    if method=="CoxRTL":
                        print(key,{k:x["status"] for k,x in row.get("variants",{}).items()},flush=True)
                    else:print(key,row["status"],flush=True)
                shutil.rmtree(inp)
            need(len(report["rows"])==60,"incomplete preflight")
            report["status"]="PREFLIGHT_COMPLETE_REVIEW_REQUIRED_HOLD_SCIENTIFIC_FITS"
        except Exception:
            report["status"]="HOLD_PREFLIGHT_INTERRUPTED";report["error"]=traceback.format_exc()
            print(report["error"],file=sys.stderr)
        m.write(out/"REPORT.json",report);dest=m.package(out)
        print(report["status"]);print("REVIEW_ZIP:",dest)
        if sys.platform=="darwin":subprocess.run(["open","-R",str(dest)],check=False)
if __name__=="__main__":main()
