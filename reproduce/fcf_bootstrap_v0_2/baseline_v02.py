"""Reusable baseline v0.2: certified inequalities, not a future-risk model.

CLI example:
    python3 baseline_v02.py --nav nav_reconstructed_50.csv --h 1 --loss 2

CSV requires chronological unique `date`, `nav`, `cumulative_nav`. No
distribution adjustments are inferred: reject a changed cumulative/unit gap.
"""
import argparse
import csv
import json
from fractions import Fraction as F
from pathlib import Path
from itertools import combinations
import numpy as np
import sympy as sp
from moment_sdp import candidate, rational_certificate, singular_fixed, outward_box, outward_float
from stat_utils import confidence_boxes


def exact_moments(x,d=2):
    return [sum(v**k for v in x)/len(x) for k in range(2*d+1)]


def fixed_probability_interval(m,c,event='le'):
    """Certified bounds for P(X<=c) or P(X<c) with exact valid moments on R.

    For singular moment sequences, the forced support resolves threshold atoms.
    Otherwise the continuous-polynomial certificates may be nonsharp at atoms;
    the returned interval is nevertheless valid for either event.
    """
    if event not in ('le','lt'):raise ValueError('event must be le or lt')
    m=list(map(F,m)); c=F(c); d=(len(m)-1)//2
    if len(m) not in (3,5) or m[0]!=1:raise ValueError('Expected normalized moments through degree 2 or 4')
    H=sp.Matrix(d+1,d+1,lambda i,j:sp.Rational(m[i+j].numerator,m[i+j].denominator))
    for k in range(1,d+2):
        for idx in combinations(range(d+1),k):
            if H.extract(idx,idx).det()<0:raise ValueError('Moment matrix is not PSD')
    exact=singular_fixed(m,c)
    if exact is not None:
        # The exact formula is supplied via support and weights. For these
        # degenerate cases interval endpoints need not be representable as floats.
        roots=list(map(sp.sympify,exact['support']));weights=list(map(sp.sympify,exact['weights']))
        cs=sp.Rational(c.numerator,c.denominator)
        p=sp.simplify(sum(w for w,r in zip(weights,roots) if (r<=cs if event=='le' else r<cs)))
        if p.is_Rational:
            pr=F(int(p.p),int(p.q));lo=outward_float(pr,-1);hi=outward_float(pr,1)
        else:
            # Return exact algebraic endpoint; floats are approximate only.
            lo=hi=None
        return {'lower':lo,'upper':hi,'exact_single_probability':str(p),'forced_support':exact,'event':event,'scope':'exact moments'}
    return dual_interval(d,c,event,m=m)


def dual_interval(d,c,event='le',m=None,box=None):
    if event not in ('le','lt'):raise ValueError('event must be le or lt')
    kw={'m':m} if m is not None else {'box':box}
    cert=[]
    for side in (-1,1):
        coef, val, status=candidate(d,F(c),side,**kw)
        q=rational_certificate(coef,F(c),side,**kw)
        q['numeric_objective']=val;q['numeric_status']=status;cert.append(q)
    lo=1-F(cert[1]['certified_upper_exact']);hi=F(cert[0]['certified_upper_exact'])
    return {'lower':outward_float(lo,-1),'upper':outward_float(hi,1), 'lower_exact':str(lo),'upper_exact':str(hi),
            'event':event,'scope':'exact moments' if m is not None else 'conditional on statistical box (coverage unestablished)',
            'lower_uses_closed_complement':True,'certificate_left':cert[0],'certificate_right':cert[1]}


def run_nav(path,h,loss,B=4000,b=None,seed=245740,event='le'):
    with open(path) as f: rows=list(csv.DictReader(f))
    days=[r['date'] for r in rows]
    if days!=sorted(set(days)):raise ValueError('Dates must be unique and sorted ascending, no implicit reorder')
    V=[F(r['nav']) for r in rows]
    if any(v<=0 for v in V):raise ValueError('Nonpositive NAV')
    if len({F(r['cumulative_nav'])-v for r,v in zip(rows,V)})!=1:
        raise ValueError('Cumulative/unit gap changes: supply correctly adjusted NAV in a separate verified dataset')
    if len(V)<=h:raise ValueError('Not enough observations')
    scale=F(1 if h==1 else 2); c=-F(loss)/scale
    x=[100*(V[j+h]/V[j]-1)/scale for j in range(len(V)-h)]
    if b is None:b=5 if h==1 else 10
    boot=confidence_boxes(x,b,B,np.random.default_rng(seed+h),alpha=.025)
    box=outward_box(boot['simultaneous']);m=exact_moments(x)
    ans={'n':len(x),'h':h,'threshold_percent':-float(F(loss)),'scale':str(scale),
         'event':event,'empirical':sum((v<=c if event=='le' else v<c) for v in x)/len(x),
         'statistical_box':[[str(a),str(z)] for a,z in box],'block':b,'B':B,'seed':seed+h,'nominal_per_horizon':.975,
         'statistical_status':'Heuristic sensitivity interval; joint empirical coverage substantially below nominal in the audits.'}
    for name in ('fixed','conditional_box'):
        ds={}
        for d in (1,2):
            ds[str(2*d)]=fixed_probability_interval(m[:2*d+1],c,event) if name=='fixed' else dual_interval(d,c,event,box=box)
        if all(ds[str(k)]['upper'] is not None for k in (2,4)):
            ds['nested4']={'lower':max(ds['2']['lower'],ds['4']['lower']), 'upper':min(ds['2']['upper'],ds['4']['upper'])}
        ans[name]=ds
    return ans


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--nav',default=str(Path(__file__).with_name('nav_reconstructed_50.csv')))
    ap.add_argument('--h',type=int,choices=[1,5],default=1);ap.add_argument('--loss',default='2')
    ap.add_argument('--B',type=int,default=4000);ap.add_argument('--block',type=int)
    ap.add_argument('--seed',type=int,default=245740);ap.add_argument('--event',choices=['le','lt'],default='le')
    a=ap.parse_args()
    if F(a.loss)<=0:ap.error('loss must be a positive percent')
    print(json.dumps(run_nav(a.nav,a.h,a.loss,a.B,a.block,a.seed,a.event),indent=2))
