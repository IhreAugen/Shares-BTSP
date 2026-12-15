"""Offline replay of this snapshot. Rebuild derived output in the project directory."""
import argparse
import subprocess
import sys
import time
from pathlib import Path


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--no-plot',action='store_true',help='Only require NumPy and SciPy.')
    args=parser.parse_args()
    root=Path(__file__).resolve().parent
    jobs=['prepare','links','forecast','diagnostics','replication','source_test','check']
    if not args.no_plot:jobs.append('plot')
    for job in jobs:
        start=time.monotonic()
        subprocess.run([sys.executable,'-B',str(root/(job+'.py'))],cwd=root,check=True)
        print(f'{job} completed in {time.monotonic()-start:.2f} s',flush=True)
