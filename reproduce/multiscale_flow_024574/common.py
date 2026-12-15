"""Single-threaded numerical helpers and paired, date-level bootstrap draws."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'

import csv
import math
import numpy as np
from prepare import P, C, MARKET, STOCKS, SECTORS, save

B=4000
SEED=245741
OOS='20210101'


def read():
    with (P/'panel.csv').open() as f:
        rows=list(csv.DictReader(f))
    dates=np.array([r['date'] for r in rows])
    prices={k:np.array([float(r[k]) if r[k] else np.nan for r in rows]) for k in rows[0] if k!='date'}
    return dates,prices


def write(name,rows):
    with (P/name).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def daily(level):
    r=np.full_like(level,np.nan)
    r[1:]=100*(level[1:]/level[:-1]-1)
    return r


def block_means(values,length,seed=SEED):
    """Resample contiguous dates together. Missing-data indicators can be columns."""
    n,k=values.shape
    blocks=math.ceil(n/length)
    starts=np.random.default_rng(seed).integers(n,size=(B,blocks))
    sums=np.vstack((np.zeros((1,k)),np.cumsum(np.vstack((values,values[:length])),axis=0)))
    rolling=sums[length:n+length]-sums[:n]
    last=n-(blocks-1)*length
    draws=np.empty((B,k))
    for s in range(0,B,96):
        j=starts[s:s+96]
        draws[s:s+96]=(rolling[j[:,:-1]].sum(1)+sums[j[:,-1]+last]-sums[j[:,-1]])/n
    return draws


def mean_intervals(values,length):
    valid=np.isfinite(values)
    count=values.shape[1]
    both=np.column_stack((np.where(valid,values,0),valid))
    draws=block_means(both,length)
    means=draws[:,:count]/draws[:,count:]
    return np.column_stack((np.nanmean(values,axis=0),np.quantile(means,[.025,.975],axis=0).T))
