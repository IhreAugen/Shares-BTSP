"""49-day circular block bootstrap, with the same six features in every draw."""
import csv
import os
from fractions import Fraction as F
from pathlib import Path

# Keep all vector/matrix work single-threaded, including on Apple Accelerate.
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key] = '1'
import numpy as np

P = Path(__file__).resolve().parent
PRIOR = P.parent/'joint_tail_024574'
N, B, SEED, BLOCK, LEVEL = 49, 4000, 245741, 5, .95
NAMES = ('E[X]','E[X^2]','E[X^3]','E[X^4]','E[H]','E[H^2]')
NONNEG = [1,3,4,5]


def load_daily():
    with (PRIOR/'nav.csv').open() as src:
        nav = list(csv.DictReader(src))
    loss = [100*(1-(F(b['nav'])+F(b['cash_per_unit']))/F(a['nav'])) for a,b in zip(nav,nav[1:])]
    return nav,loss


def features(x):
    x = np.asarray(x,dtype=float)
    h = np.maximum(x-1,0)
    return np.stack((x,x*x,x**3,x**4,h,h*h),axis=-1)


def weights(block=BLOCK, seed=SEED, draws=B):
    """One row of counts per draw. Last block is truncated to obtain exactly 49 days."""
    if not 1<=block<=N:
        raise ValueError('invalid block length')
    count = (N+block-1)//block
    starts = np.random.default_rng(seed).integers(N,size=(draws,count))
    idx = ((starts[:,:,None]+np.arange(block))%N).reshape(draws,-1)[:,:N]
    bins = idx+N*np.arange(draws)[:,None]
    w = np.bincount(bins.ravel(),minlength=draws*N).reshape(draws,N)
    assert np.all(w.sum(axis=1)==N)
    return w / N


def joint_box(f, w):
    """Max standardized absolute deviation; a single critical value for six moments."""
    if f.shape!=(N,6):
        raise ValueError(f'expected ({N},6), got {f.shape}')
    center = f.mean(axis=0)
    delta = w @ f - center
    sd = delta.std(axis=0,ddof=1)
    # Constant bootstrap features can acquire machine-level scatter under summation.
    active = sd > 32*np.finfo(float).eps*np.max(np.abs(f),axis=0)
    sd[~active] = 0.
    z = np.divide(delta,sd,out=np.zeros_like(delta),where=active)
    q = float(np.quantile(np.max(np.abs(z),axis=1),LEVEL,method='higher'))
    lo,hi = center-q*sd,center+q*sd
    lo[NONNEG] = np.maximum(0,lo[NONNEG])
    return center,sd,q,lo,hi
