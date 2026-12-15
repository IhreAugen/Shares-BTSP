"""Replay from input returns and saved certificates, without the fitting routines."""
import csv
import json
import math
import os
import statistics
import sys
from fractions import Fraction as F
from pathlib import Path

for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
import sympy as sp

P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent/'fcf_bootstrap_v0_2'))
from moment_sdp import nonnegative_halfline


def load(file):
    return (P/file).read_text()


def values(x):
    h=x-1 if x>1 else F(0)
    score=F(1) if x>=2 else (2*x-3)**2 if 2*x>3 else F(0)
    return [x,x**2,x**3,x**4,h,h**2,h*(h-F(1,2)),score]


def bootstrap_reference():
    with (P.parent/'fcf_bootstrap_v0_2'/'returns_h1.csv').open() as src:
        xs=[-F(r['return_pct_exact']) for r in csv.DictReader(src)]
    assert len(xs)==49 and sum(x>=2 for x in xs)==0
    data=np.array([values(x) for x in xs],dtype=float)
    reference=json.loads(load('focal.json'))
    assert np.max(abs(data.mean(0)-reference['centers']))<1e-13
    assert sum(data[:,7]>0)==reference['score_positive']==1
    log_product=sum(math.log1p(-u) for u in data[:,7])
    assert abs(-math.expm1((math.log(.05)+log_product)/49)-reference['bounded_score_betting_upper'])<2e-15
    starts=np.random.default_rng(245741).integers(49,size=(4000,10))
    idx=((starts[:,:,None]+np.arange(5))%49).reshape(4000,50)[:,:49]
    # Explicit sample rows, independently of the count-weight design matrix.
    delta=data[idx].mean(axis=1)-data.mean(axis=0)
    sd=delta.std(axis=0,ddof=1)
    boxes={}
    errors=[]
    for n in (6,7,8):
        maxima=np.abs(delta[:,:n]/sd[:n]).max(axis=1)
        q=np.sort(maxima)[math.ceil(.95*(len(maxima)-1))]
        errors.append(abs(float(q)-reference['critical'][str(n)]))
        center=data.mean(axis=0)[:n]
        lo=center-q*sd[:n]
        hi=center+q*sd[:n]
        for j in (1,3,4,5,7):
            if j<n: lo[j]=max(lo[j],0)
        if n==8: hi[7]=min(hi[7],1)
        boxes[n]=list(zip(lo,hi))
    assert max(errors)<1e-11
    six,seven,eight=boxes.values()
    return dict(original_six=six,original_plus_direction=six+seven[6:],
                joint7_projected_six=seven[:6],joint7_direction=seven,
                joint8_projected_seven=eight[:7],joint8_all=eight,
                original_plus_direction_and_score=six+seven[6:]+eight[7:]),max(errors)


def check_majorant(coeff):
    """Rational substitutions map all intervals onto a half-line with positive denominator."""
    u=sp.Symbol('u')
    mid=sp.Rational(3,2)
    xs=(1-u,(1+mid*u)/(1+u),(mid+2*u)/(1+u),2+u)
    coeff=list(map(sp.Rational,coeff))+[sp.S.Zero]*(9-len(coeff))
    for k,x in enumerate(xs):
        h=x-1 if k else sp.S.Zero
        y=[0,0,(2*x-3)**2,1][k]
        vec=[1,x,x**2,x**3,x**4,h,h**2,h*(h-sp.S.Half),y]
        expr=sum(a*b for a,b in zip(coeff,vec))-int(k==3)
        if k in (1,2): expr*=(1+u)**4
        poly=sp.Poly(sp.cancel(expr),u,domain=sp.QQ)
        assert nonnegative_halfline([F(str(v)) for v in reversed(poly.all_coeffs())])
    assert coeff[0]+sum(a*v for a,v in zip(coeff[1:],values(F(2))))>=1


def verify_case(case,reference):
    bounds=[(F(l),F(r)) for l,r in case['bands']]
    assert len(bounds)==len(reference)
    errors=[max(float(l)-a,b-float(r)) for (l,r),(a,b) in zip(bounds,reference)]
    max_distance=float(np.max(np.abs(np.array(bounds,dtype=float)-reference)))
    assert max(errors)<1e-13 and max_distance<3e-12
    coeff=list(map(F,case['upper']['coefficients']))
    assert len(coeff)==1+len(bounds)
    check_majorant(coeff)
    upper=coeff[0]+sum(a*(h if a>=0 else l) for a,(l,h) in zip(coeff[1:],bounds))
    assert upper==F(case['upper']['upper_exact'])
    nodes=list(map(F,case['witness']['nodes']))
    weights=list(map(F,case['witness']['weights']))
    assert len(nodes)==len(weights) and min(weights)>=0 and sum(weights)==1
    moments=[sum(w*v for w,v in zip(weights,col)) for col in zip(*(values(x) for x in nodes))]
    assert all(l<=m<=h for m,(l,h) in zip(moments,bounds))
    lower=sum(w for w,x in zip(weights,nodes) if x>=2)
    assert F(case['witness']['lower_exact'])==lower<=upper
    return dict(lower_pct=100*float(lower),upper_pct=100*float(upper),gap_pp=100*float(upper-lower),
                witness_EG=float(moments[6]),box_replay_max_difference=max_distance)


def simple_inequality(certificates):
    # Select the simple square x^2*(3x+2)^2, round the G loading to 1000,
    # then make the constant/linear/quadratic part a perfect square on x>1.
    h=sp.Symbol('h')
    numerator=(1+h)**2*(5+3*h)**2+670*h**2+1000*h*(h-sp.S.Half)
    assert sp.expand(numerator-(42*h-5)**2-48*h**3-9*h**4)==0
    assert numerator.subs(h,1)==1426
    c=[F(a,1426) for a in (0,0,4,12,9,0,670,1000)]
    check_majorant(c)
    caps={}
    for label in ('original_plus_direction','joint7_direction'):
        band=certificates[label]['bands']
        cap=sum(a*F(b[1]) for a,b in zip(c[1:],band))
        assert cap>=F(certificates[label]['upper']['upper_exact'])
        caps[label]=dict(exact=str(cap),pct=100*float(cap))
    return caps


def check_tracking():
    rows=list(csv.DictReader(load('daily.csv').splitlines()))
    dates=np.array([r['day'] for r in rows])
    fund,etf=[np.array([-100*math.log(float(1+F(r[k]))) for r in rows]) for k in ('fund_return','etf_return')]
    end=sum(dates<='2026-09-07')
    assert end==265
    saved=json.loads(load('tracking.json'))
    event=[F(r['fund_return'])<=F(-1,50) for r in rows]
    assert len(event)==saved['all_days'] and sum(event)==saved['all_fund_events']
    errors=[]
    for lag in (0,1):
        design=np.stack([np.ones(len(etf)-lag),etf[:len(etf)-lag]],axis=1)
        a,b=np.linalg.lstsq(design[:end-lag],fund[lag:end],rcond=None)[0]
        prefix='lag' if lag else 'factor'
        errors.extend([abs(a-saved[prefix+'_intercept_log_pp']),abs(b-saved[prefix+'_beta'])])
        for vals in saved['periods'].values():
            interval=(dates[lag:]>=vals['first_date'])&(dates[lag:]<=vals['last_date'])
            rmse=np.sqrt(np.mean((fund[lag:][interval]-design[interval]@[a,b])**2))
            errors.append(abs(rmse-vals['lag_rmse_log_pp' if lag else 'frozen_factor_rmse_log_pp']))
            if lag:
                mean_rmse=np.sqrt(np.mean((fund[lag:][interval]-fund[1:end].mean())**2))
                errors.append(abs(mean_rmse-vals['constant_rmse_log_pp']))
            else:
                e=(fund[interval]-a-b*etf[interval]).tolist()
                v=statistics.pvariance(e)
                d=saved['margin']-statistics.mean(e)
                noise=v/(v+d*d)
                hits=sum(a+b*y+saved['margin']>=-100*math.log(.98) for y in etf[interval])
                errors.append(abs(hits/len(e)+noise-vals['factor_empirical_transfer_bound']))
    assert max(errors)<1e-12
    return float(max(errors))


def run():
    reference,qerr=bootstrap_reference()
    certs=json.loads(load('certificates.json'))
    assert set(reference)==set(certs)
    results={k:verify_case(certs[k],v) for k,v in reference.items()}
    assert results['original_six']['witness_EG']>float(F(certs['joint7_direction']['bands'][6][1]))
    comparison=json.loads(load('coverage_new.json'))
    old=json.loads((P.parent/'joint_bootstrap_024574'/'coverage.json').read_text())
    for k,v in comparison['simulations'].items():
        prior='post_training_shift' if k=='shift_after_training' else k
        assert v['counts']['six']==old['models'][prior]['joint_hits']
    paired=list(csv.DictReader(load('adjacent_windows.csv').splitlines()))
    assert len(paired)==230 and all(r['train_end']<r['test_start'] for r in paired)
    for k,n in comparison['fund_history']['adjacent_windows']['hits'].items():
        assert sum(r[k]=='True' for r in paired)==n
    result=dict(exact_majorants_and_witnesses=results,elementary_caps=simple_inequality(certs),
                critical_replay_max_error=qerr,tracking_replay_max_error=check_tracking(),
                old_six_coverage_counts_reproduced=True,
                development_correction='An integer hinge zero divided by two created a float in rational LP reconstruction. Replaced it with Fraction(0) and reran all cases.')
    (P/'verification.json').write_text(json.dumps(result,indent=2))
    print('Verified',len(results),'cases. Largest gap in percentage points',max(v['gap_pp'] for v in results.values()))
    print(result['elementary_caps'],qerr,result['tracking_replay_max_error'])


if __name__=='__main__':run()
