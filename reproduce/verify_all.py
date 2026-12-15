"""Check snapshot integrity and headline results, optionally replay in a disposable tree."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
FLOW = "multiscale_flow_024574"
JOBS = [
    ("fcf_bootstrap_v0_2", "05_verify_certificates.py"),
    ("joint_tail_024574", "verify.py"),
    ("joint_bootstrap_024574", "verify_ranges.py"),
    ("indicator_constraints_024574", "verify_new.py"),
    ("joint_factor_024574", "verify_factor.py"),
    ("lagged_signals_024574", "reproduce.py"),
    ("delay_psd_024574", "reproduce.py"),
    (FLOW, "reproduce.py"),
]

def require(ok, msg):
    if not ok:
        raise ValueError(msg)

def rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))

def verify_files(base, manifest):
    for key, expected in manifest.items():
        digest = hashlib.sha256((base / key).read_bytes()).hexdigest()
        require(digest == expected, f"SHA-256 mismatch: {key}")

def quick():
    files = json.loads((ROOT / "archive/files.json").read_text())
    verify_files(ROOT, files)
    flow = ROOT / "reproduce" / FLOW
    points = rows(flow / "supplement_points.csv")
    summary = rows(ROOT / "results/fund_5d.csv")
    for variant in ("units", "strict"):
        obs = [r for r in rows(flow / f"fund_{variant}_5_predictions.csv") if r["scored"]=="1"]
        require(all(r["flow_end"] < r["day"] < r["end"] <= "20261210" and r["fit"] <= r["day"] for r in obs), "time")
        require(len(obs)==len({r["day"] for r in obs}),"duplicate dates")
        for row in (r for r in summary if r["variant"]==variant):
            key = row["model"]
            y = [float(r["actual"]) for r in obs]
            x = [float(r[key]) for r in obs]
            hits = [a*b>0 for a,b in zip(x,y)]
            mask = [float(r["shock"])==1 for r in obs]
            rmse = math.sqrt(statistics.mean((a-b)**2 for a,b in zip(x,y)))
            vals = [len(x), sum(hits), sum(mask), sum(a and b for a,b in zip(hits,mask)),
                    statistics.correlation(x,y), rmse]
            for name,v in zip(["n","correct","events","event_correct","corr","rmse_pp"],vals):
                require(math.isclose(v,float(row[name]),abs_tol=1e-10), f"{variant} {key} {name}")
    stocks = rows(ROOT / "results/stock_5d.csv")
    lifted = {(r["sample"],r["metric"]):float(r["estimate"])
              for r in rows(flow/"supplement_metrics.csv") if r["model"]=="fourth" and
              r["subset"]=="all" and r["block"]=="20" and r["h"]=="5" and r["variant"]=="strict"}
    for sample in ("stock","external"):
        obs = rows(flow / f"rank_{sample}_5.csv")
        for row in (s for s in stocks if s["sample"]==sample):
            require(len(obs)==int(row["n"]),sample)
            for field in ("ic","spread_bp","excess_bp"):
                # The later quadratic lift is archived in the separate supplement.
                if row["model"]=="fourth":
                    val = lifted[sample,field]
                else:
                    val = statistics.mean(float(r[row["model"]+"_"+field]) for r in obs)
                require(math.isclose(val,float(row[field]),abs_tol=1e-9),field)
    expected = {(r["sample"],r["variant"],r["model"]) for r in points
                if r["h"]=="5" and r["subset"]=="all" and r["model"]=="mix4"}
    require(expected=={("fund","strict","mix4"),("fund","units","mix4"),("stock","strict","mix4"),("external","strict","mix4")}, "sample coverage")
    require(len(summary)==18 and len(stocks)==26,"summary table coverage")
    print(f"OK {len(files)} archived files, {len(summary)} fund and {len(stocks)} stock comparisons",flush=True)

def run(work,no_plot):
    root = work / "stages"
    shutil.copytree(ROOT / "reproduce",root)
    env = os.environ.copy()
    for key in ["OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","BLIS_NUM_THREADS"]:
        env[key] = "1"
    env.pop("PYTHONOPTIMIZE",None)
    env["MPLCONFIGDIR"] = str(work / "mpl")
    def job(folder,script,args):
        p = subprocess.run([sys.executable,"-B",script,*args],cwd=folder,env=env,
                           text=True,capture_output=True)
        (work / (folder.name+"-"+Path(script).stem+".log")).write_text(p.stdout+p.stderr)
        if p.returncode:
            print(p.stdout[-1500:],p.stderr[-2400:],file=sys.stderr)
            raise SystemExit(p.returncode)
        print("OK",folder.name,script,flush=True)
    for folder,script in JOBS:
        args = ["--no-plot"] if script=="reproduce.py" and no_plot else []
        if folder==FLOW:
            args.extend(["--out",str(work/"rebuilt")])
        job(root/folder,script,args)
    rebuilt=work/"rebuilt"
    shutil.copytree(root/FLOW/"checks",rebuilt/"checks",ignore=shutil.ignore_patterns("*.csv"))
    job(rebuilt,"checks/episodes.py",[])
    for f in (root/FLOW/"checks").glob("*.csv"):
        require(f.read_bytes()==(rebuilt/"checks"/f.name).read_bytes(),f.name)
    generated=json.loads((ROOT/"archive/derived-arrays.json").read_text())
    for path,meta in generated.items():
        stage,file=path.split("/",1)
        verify_files(rebuilt if stage==FLOW else root/stage,{file:meta["sha256"]})
    print("OK",len(generated),"regenerated arrays and three episode tables")
    print((rebuilt/"replay_result.json").read_text())

if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--full",action="store_true")
    cli.add_argument("--no-plot",action="store_true")
    cli.add_argument("--out",type=Path,help="New folder for the full replay")
    opt=cli.parse_args()
    quick()
    if opt.full:
        if opt.out:
            opt.out.mkdir(parents=True,exist_ok=False)
            run(opt.out.resolve(),opt.no_plot)
        else:
            with tempfile.TemporaryDirectory(prefix="shares-btsp-") as tmp:
                run(Path(tmp),opt.no_plot)
