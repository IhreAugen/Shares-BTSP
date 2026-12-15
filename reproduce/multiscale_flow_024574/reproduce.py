"""Recompute everything offline from the archived source files into a new, empty location."""
from pathlib import Path
import argparse,hashlib,json,sys,os,time,subprocess,tempfile,shutil,platform,resource
P=Path(__file__).resolve().parent
FIXED=['design.json','replication_design.json','protocol.json','study_plan.json','cleaning.json','additional_plan.json',
       'manifest.jsonl','sources_new.jsonl','sources_units.jsonl','previous_fund.csv','previous_buckets.csv',
       'signal_snapshot.json','delay_snapshot.json','fund_daily.csv','fund_scores.json','stock_scores.json',
       'verification.json','edges.json','prospective_20261211.json']
JOBS=['prepare','assemble','regimes','placebo','pair_specific','edge_holdout','moments','restricted',
      'scoring','mixed_edges','stress_edges','case_audit','fund_shares','fourth','rank_flow','supplement_scores',
      'event_windows','sector_increment','verify_clock','verify_solve','verify_stats','freeze','plot']

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def inputs():
    items=[P/f for f in FIXED]+sorted(P.glob('*.py'))
    for folder in ['raw','raw_new','raw_units']:
        items.extend(sorted(x for x in (P/folder).iterdir() if x.is_file() and not x.name.startswith(('probe_','.'))))
    return items

def expected():
    # Recompute original panel.csv from the unmodified full-price snapshot too.
    return sorted(x for x in P.iterdir() if x.is_file() and x.name not in FIXED and
            x.suffix in ['.json','.npz','.npy','.csv','.png'] and x.name!='quality.json')

def hashes():
    return dict(sources={str(x.relative_to(P)):sha(x) for x in inputs()},
                generated={x.name:sha(x) for x in expected()})

def run(out,no_plot):
    source=json.loads((P/'checks/fingerprints.json').read_text())
    assert {str(x.relative_to(P)):sha(x) for x in inputs()}==source['sources'],'Input file changed'
    for x in inputs():
        dest=out/x.relative_to(P)
        dest.parent.mkdir(exist_ok=True)
        shutil.copyfile(x,dest)
    # Do not transfer any computed arrays or target results. Locked forecasts only enter freeze.py at the end.
    assert not list(out.glob('*.npz')) and not (out/'panel.csv').exists()
    began=time.monotonic()
    log=dict(python=sys.version.split()[0],platform=platform.system(),sequence=[],parallel_jobs=1)
    for job in JOBS:
        if no_plot and job=='plot':continue
        tick=time.monotonic()
        proc=subprocess.run([sys.executable,'-B',str(out/(job+'.py'))],cwd=out,capture_output=True,text=True)
        elapsed=round(time.monotonic()-tick,3)
        m=dict(job=job,seconds=elapsed,status=proc.returncode)
        log['sequence'].append(m)
        print(job,elapsed,proc.returncode,flush=True)
        (out/(job+'.log')).write_text(proc.stdout+proc.stderr)
        if proc.returncode:
            print(proc.stdout[-500:],proc.stderr[-1800:],file=sys.stderr)
            raise SystemExit(proc.returncode)
    check={k:v for k,v in source['generated'].items() if not (no_plot and k.endswith('.png'))}
    mismatches=[s for s,hash0 in check.items() if not (out/s).is_file() or sha(out/s)!=hash0]
    rss=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    log.update(seconds=round(time.monotonic()-began,3),hash_comparisons=len(check),source_files=len(source['sources']),
               byte_differences=mismatches,peak_child_rss_mib=round(rss/(1024**2 if sys.platform=='darwin' else 1024),2))
    (out/'replay_result.json').write_text(json.dumps(log,indent=2,ensure_ascii=False)+'\n')
    print('seconds',log['seconds'],'checked',len(check),'different',mismatches,flush=True)
    if mismatches:raise SystemExit('Byte differences. Check versions, BLAS and fonts before interpreting them.')

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--out',type=Path,help='Optional new, non-existing output directory')
    cli.add_argument('--no-plot',action='store_true',help='Skip figure and font dependency')
    args=cli.parse_args()
    if args.out:
        args.out.mkdir(exist_ok=False,parents=True)
        run(args.out.resolve(),args.no_plot)
    else:
        with tempfile.TemporaryDirectory(prefix='fcf_replay_') as root:run(Path(root),args.no_plot)
