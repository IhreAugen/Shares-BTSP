"""Rebuild all model outputs from included snapshots without network access."""
import argparse,subprocess,sys,time
from pathlib import Path
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--no-plot',action='store_true')
    args=parser.parse_args()
    jobs=['prepare','dataset','edges','projections','extras','evaluate','pair_check','verify']
    if not args.no_plot:jobs.append('compare_plot')
    p=Path(__file__).resolve().parent
    for job in jobs:
        tick=time.monotonic()
        subprocess.run([sys.executable,'-B',str(p/(job+'.py'))],cwd=p,check=True)
        print(f'{job} finished in {time.monotonic()-tick:.2f} s',flush=True)
