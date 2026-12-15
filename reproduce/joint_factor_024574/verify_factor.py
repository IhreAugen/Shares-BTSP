"""Independent checks of the probability sandwiches, resampling and chronological scoring.

No optimization module is imported. Polynomial signs use root isolation in x.
The ETF law is checked by interval evaluation, not by rounding an eigenvalue.
"""
import csv
import json
import math
import os
import sys
from fractions import Fraction as F
from pathlib import Path

for k in ('OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
import numpy as np
import sympy as sp
from mpmath import iv

P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent/'joint_tail_024574'))
from verify import nonnegative
iv.dps=45
X=sp.Symbol('x')


def load(name):
    return json.loads((P/name).read_text())


def interval(r):
    q=F(str(r))
    return iv.mpf(q.numerator)/q.denominator


def indicators(x):
    if x<=1: h=iv.mpf(0)
    elif x>1: h=x-1
    else: raise ValueError('Ambiguous hinge interval')
    return [x,x*x,x**3,x**4,h,h*h,h*(h-interval('1/2'))]


def check_law(w,band):
    a,b=interval(w['a']),interval(w['b'])
    moments=[iv.mpf(0) for _ in range(22)]
    mass=F(0)
    event=F(0)
    for g in w['groups']:
        x,d,m=map(F,(g['x'],g['spread'],g['mass']))
        assert m>0 and d>=0 and x+d<100
        mass+=m
        atoms=[x-d,x+d]
        logs=[-100*iv.log(interval(1-z/100)) for z in atoms]
        v=((logs[0]+logs[1])/2-a)/b
        t=100*(1-iv.exp(-v/100))
        nc=iv.mpf(0)
        for z,u in zip(atoms,logs):
            n=u-a-b*v
            nc+=n
            event+=m/2 if z>=2 else F(0)
            vals=indicators(interval(z))+[u,u**2,v,v**2,u*v,a,b,n**2]+indicators(t)
            moments=[old+interval(m/2)*val for old,val in zip(moments,vals)]
        # N is exactly centered by the group definition; this checks its evaluation.
        assert 0 in nc and abs(nc)<1e-38
    assert mass==1 and event==F(w['tail_exact'])
    for i,(value,(lo,hi)) in enumerate(zip(moments,band)):
        assert value>=interval(lo) and value<=interval(hi),(i,value,lo,hi)
        assert abs(value-interval(w['coordinates'][i]))<1e-10
    return event


def check_upper(record,band):
    c=list(map(F,record['coefficients']))
    lam=F(record['multiplier'])
    assert lam>=0
    cost=c[0]+sum(v*F(str(b[int(v>=0)])) for v,b in zip(c[1:],band[:7]))
    if lam:cost+=lam*F(str(band[8][1]))
    assert cost==F(record['exact']) and F(record['upper'])>=cost
    assert record['upper']-float(cost)<1e-15
    for lo,hi,active,tail in [(None,1,False,0),(1,2,True,0),(2,None,True,1)]:
        h=X-1 if active else sp.S.Zero
        p=sum(sp.Rational(d)*X**i for i,d in enumerate(c[:5]))
        p+=c[5]*h+c[6]*h**2+c[7]*h*(h-sp.S.Half)
        p+=lam*(X**2+X**3/100)-tail
        assert nonnegative(sp.Poly(p,X,domain=sp.QQ),lo,hi)
    return cost


def empirical(x,t):
    def seven(z):
        h=np.clip(z-1,0,None)
        return [z,z*z,z**3,z**4,h,h*h,h*(h-.5)]
    u,v=[-100*np.log1p(-z/100) for z in (x,t)]
    # Fit U-.95 V instead of U. This reduces cancellation in the variance check.
    err=u-.95*v
    return np.array(seven(x)+[u,u*u,v,v*v,u*v,err,err*err,err*v]+seven(t)).T


def direct_box(f,weights):
    m=weights@f
    u,v=m[:,7],m[:,9]
    intercept,err2,cross=m[:,12:15].copy().T
    cov=cross-intercept*v
    correction=cov/(m[:,10]-v*v)
    m[:,12:15]=np.column_stack((intercept-correction*v,.95+correction,err2-intercept**2-correction*cov))
    delta=m[1:]-m[0]
    sd=delta.std(axis=0,ddof=1)
    standardized=np.divide(abs(delta),sd,out=np.zeros_like(delta),where=sd>0)
    out=[]
    for n in (22,7):
        q=np.partition(standardized[:,:n].max(axis=1),3800)[3800]
        band=m[0,:n,None]+np.outer(sd[:n],[-q,q])
        for k in [1,3,4,5,8,10,14,16,18,19,20]:
            if k<n: band[k,0]=max(0,band[k,0])
        out.append(band)
    return out


def index_weights(block=5,seed=245741):
    start=np.random.default_rng(seed).integers(0,49,size=(4000,math.ceil(49/block)))
    idx=np.column_stack([(start[:,j//block]+j%block)%49 for j in range(49)])
    w=np.zeros((4001,49))
    w[0]=1
    for j in range(49):
        w[np.arange(1,4001),idx[:,j]]+=1
    assert np.all(w.sum(1)==49)
    return w/49


def reference():
    with (P.parent/'indicator_constraints_024574'/'daily.csv').open() as fp:
        rows=list(csv.DictReader(fp))
    x,t=[np.array([float(-100*F(r[k])) for r in rows]) for k in ('fund_return','etf_return')]
    return [r['day'] for r in rows],x,empirical(x,t)


def rolling(dates,x,f,w):
    with (P/'next_day.csv').open() as fp: rows=list(csv.DictReader(fp))
    certs=load('rolling_certificates.json')
    laws=load('rolling_witnesses.json')
    assert len(certs)==len(laws)==len(rows)==len(dates)-49
    max_diff=0
    lower=[]
    caps=[]
    scores=[]
    hits=[]
    future=0
    for i,(r,c,law) in enumerate(zip(rows,certs,laws),49):
        assert dates[i-49]==r['first'] and dates[i-1]==r['last']<dates[i]==r['test']==c['test']==law['test']
        history=f[i-49:i]
        joint,old=direct_box(history,w)
        max_diff=max(max_diff,float(np.abs(joint-c['band']).max()),float(np.abs(old-c['old']).max()))
        rate=check_law(law,c['band'])
        lower.append(rate)
        upper=check_upper(c['joint'],c['band'])
        projected=check_upper(c['projected'],c['band'])
        caps.append(min(upper,projected))
        plain=check_upper(c['fund7'],c['old'])
        assert rate<=min(projected,upper) and upper<=F(float(r['certified_upper']))
        assert abs(float(upper)-float(r['certified_upper']))<1e-15
        assert abs(float(plain)-float(r['fund7']))<1e-15
        assert float(rate)-1e-6<=float(r['psd'])<=float(upper)+1e-6
        a,b=np.linalg.lstsq(np.column_stack((np.ones(49),history[:,9])),history[:,7],rcond=None)[0]
        assert abs(a-float(r['a']))<1e-12 and abs(b-float(r['b']))<1e-12
        assert abs(f[i,7]-a-b*f[i,9]-float(r['error']))<1e-12
        hits.append(int(x[i]>=2))
        scores.append(float(r['certified_upper']))
        assert hits[-1]==int(r['hit'])
        if i+49<=len(f):
            test=f[i:i+49]
            u,v=test[:,7],test[:,9]
            a,b=np.linalg.lstsq(np.column_stack((np.ones(49),v)),u,rcond=None)[0]
            target=test.mean(0)
            target[12:15]=[a,b,np.mean((u-a-b*v)**2)]
            future+=int(np.all((joint[:,0]<=target)&(joint[:,1]>=target)))
    assert max_diff<2e-10
    high=[s for s,y in zip(scores,hits) if y]
    low=[s for s,y in zip(scores,hits) if not y]
    auc=sum((a>b)+.5*(a==b) for a in high for b in low)/(len(low)*len(high))
    results=load('replay.json')
    assert abs(auc-results['scores']['certified_upper']['auc'])<1e-14
    assert future==results['adjacent']['full']
    # A hit ranked higher than a non-hit is certain if the two enclosures are disjoint.
    comparisons=[(i,j) for i,y in enumerate(hits) if y for j,z in enumerate(hits) if not z]
    higher=sum(lower[i]>caps[j] for i,j in comparisons)
    lower_rank=sum(caps[i]<lower[j] for i,j in comparisons)
    bracket=[higher/len(comparisons),1-lower_rank/len(comparisons)]
    return dict(days=len(rows),checked_caps=3*len(rows),min_feasible_pct=100*float(min(lower)),
                auc_optimization_bracket=bracket,guaranteed_wins=higher,guaranteed_losses=lower_rank,
                max_box_difference=max_diff,direct_auc=auc,events=sum(hits),adjacent_full_hits=future)


def calibration():
    stats=load('coverage.json')['counts']
    with (P/'coverage_trials.csv').open() as fp: trials=list(csv.DictReader(fp))
    previous=load('../indicator_constraints_024574/coverage_new.json')['simulations']
    out={}
    for label,s in stats.items():
        group=[r for r in trials if r['scenario']==label]
        assert len(group)==s['n']==1000 and len(set(r['trial'] for r in group))==1000
        fails=sum(float(r['certified_cap'])<float(r['true_p']) for r in group)
        assert fails==s['cap_below_truth'] and sum(int(r['full']) for r in group)==s['full']
        if label in previous:assert previous[label]['counts']['joint7']==s['fund7']
        numeric=[r for r in group if r['psd_value']]
        assert all((float(r['psd_value'])<float(r['true_p']))==(float(r['certified_cap'])<float(r['true_p'])) for r in numeric)
        assert all(r['method']=='elementary_zero_hinge' for r in group if not r['psd_value'])
        out[label]=dict(joint_hits=s['full'],cap_failures=fails,checked_numeric_classifications=len(numeric))
    return out


def run():
    dates,x,f=reference()
    w=index_weights()
    ranges=load('ranges.json')
    sdp=load('sdp.json')
    laws=load('witnesses.json')
    out={}
    for period in ('original','latest'):
        i=dates.index(ranges[period]['last'])+1
        joint,seven=direct_box(f[i-49:i],w)
        for name in ('joint','fixed'):
            band=ranges[period][name]
            expected=joint.copy()
            if name=='fixed':expected[:7]=seven
            assert np.max(abs(expected-band))<2e-10
            records=sdp[period][name]
            ub=min(check_upper(records[k],band) for k in ('fund','log_upper'))
            lb=check_law(laws[period][name],band)
            assert lb<=ub and float(lb)-1e-7<=records['relaxation']['value']<=float(ub)+1e-7
            out[period+'_'+name]=dict(lower_pct=float(lb)*100,upper_pct=float(ub)*100,gap_pp=float(ub-lb)*100)
    out['sensitivity']=[]
    i=dates.index('2026-11-23')+1
    for r in load('sensitivity.json'):
        wt=index_weights(r['block'],r['seed'])
        reference_band,_=direct_box(f[i-49:i],wt)
        assert np.max(abs(reference_band-r['band']))<2e-10
        lo=check_law(r['witness'],r['band'])
        hi=check_upper(r['certificate'],r['band'])
        assert lo<=hi and float(lo)-1e-7<=r['psd']['value']<=float(hi)+1e-7
        out['sensitivity'].append(dict(block=r['block'],seed=r['seed'],lower_pct=100*float(lo),upper_pct=100*float(hi)))
    out['rolling']=rolling(dates,x,f,w)
    out['coverage']=calibration()
    (P/'verification.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out['rolling'])


if __name__=='__main__':run()
