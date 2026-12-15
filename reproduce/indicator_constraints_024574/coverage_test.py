"""Coverage against known marginal truths, and chronological diagnostics on fund returns."""
import csv
import json
import math
import sys
from fractions import Fraction as F

from bounds import P, sample_features, weights, np
from scipy.integrate import quad
from scipy.special import ndtr
import mpmath as mp
sys.path.insert(0,str(P.parent/'joint_bootstrap_024574'))
from coverage import normal_truth


def truths(mu,sd):
    raw,_=normal_truth(mu,sd)
    with mp.workdps(55):
        m,s=mp.mpf(str(mu)),mp.mpf(str(sd))
        g1,g2=mp.log(mp.mpf('.985')),mp.log(mp.mpf('.98'))
        def trunc(g,j):
            u=(g-m-j*s*s)/s
            return mp.exp(j*m+j*j*s*s/2)*mp.erfc(-u/mp.sqrt(2))/2
        score=trunc(g2,0)+4*sum(math.comb(2,j)*mp.mpf('98.5')**(2-j)*(-100)**j*
                                (trunc(g1,j)-trunc(g2,j)) for j in range(3))
    edge=(math.log(.98)-mu)/sd
    def integrand(z):
        x=-100*math.expm1(mu+sd*z)
        return 4*(x-1.5)**2*math.exp(-z*z/2)/math.sqrt(2*math.pi)
    true_p=float(ndtr(edge))
    assert abs(float(score)-(true_p+quad(integrand,edge,(math.log(.985)-mu)/sd)[0]))<1e-12
    return np.r_[raw,raw[5]-.5*raw[4],float(score)],true_p


def compute_bands(f,w):
    mean=f.mean(axis=0)
    delta=w@f-mean
    scale=delta.std(axis=0,ddof=1)
    active=scale>32*np.finfo(float).eps*np.max(abs(f),axis=0)
    scale[~active]=0
    maxima=np.maximum.accumulate(abs(np.divide(delta,scale,out=np.zeros_like(delta),where=active)),axis=1)
    critical=np.quantile(maxima[:,5:],.95,axis=0,method='higher')
    res={}
    for n,q in zip((6,7,8),critical):
        lo=(mean-q*scale)[:n];hi=(mean+q*scale)[:n]
        for j in (1,3,4,5,7):
            if j<n: lo[j]=max(0,lo[j])
        if n==8: hi[7]=min(1,hi[7])
        res[n]=(lo,hi)
    return res


def evaluate(bands,m,p):
    def contains(n):
        lo,hi=bands[n]
        return (lo<=m[:n])&(m[:n]<=hi)
    six,seven,eight=map(contains,(6,7,8))
    return dict(six=bool(six.all()),joint7=bool(seven.all()),old6_plus_direction=bool(six.all() and seven[6]),
                joint8=bool(eight.all()),score_moment_in_band=bool(eight[7]),
                score_upper_below_true_event=bool(bands[8][1][7]<p))


def simulations(w):
    base,p=truths(0,.007); wide,pw=truths(0,.028);new,pn=truths(-.002,.014)
    target={'iid':(base,p),'ar1':(base,p),'mixture':(.97*base+.03*wide,.97*p+.03*pw),
            'shift_after_training':(new,pn)}
    keys=list(evaluate({n:(base[:n],base[:n]) for n in (6,7,8)},base,p))
    counts={label:dict.fromkeys(keys,0) for label in target}
    for label,seq in zip(('iid','ar1','mixture'),np.random.SeedSequence(20261125).spawn(3)):
        rng=np.random.default_rng(seq)
        z=rng.standard_normal((1000,49))
        if label=='ar1':
            for t in range(1,49): z[:,t]=.4*z[:,t-1]+math.sqrt(1-.4**2)*z[:,t]
        if label=='mixture': z*=np.where(rng.random(z.shape)<.03,4,1)
        for f in sample_features(-100*np.expm1(.007*z)):
            bands=compute_bands(f,w)
            for test in ([label,'shift_after_training'] if label=='iid' else [label]):
                for k,passed in evaluate(bands,*target[test]).items(): counts[test][k]+=passed
    return {k:dict(n=1000,true_moments=m.tolist(),true_event=p,counts=counts[k]) for k,(m,p) in target.items()}


def history(w):
    with (P/'daily.csv').open() as src: rows=list(csv.DictReader(src))
    dates=[r['day'] for r in rows]; x=np.array([-float(100*F(r['fund_return'])) for r in rows])
    f=sample_features(x);cut=dates.index('2026-09-07')+1
    true=f[:cut].mean(0); p=float(np.mean(x[:cut]>=2))
    windows=[evaluate(compute_bands(f[t:t+49],w),true,p) for t in range(cut-49+1)]
    counts={k:sum(r[k] for r in windows) for k in windows[0]}
    replay=[]
    forward=[]
    for t in range(49,len(x)):
        bands=compute_bands(f[t-49:t],w)
        if t+49<=len(x):
            future=f[t:t+49].mean(0)
            future_hits=evaluate(bands,future,float(np.mean(x[t:t+49]>=2)))
            forward.append(dict(train_start=dates[t-49],train_end=dates[t-1],
                                test_start=dates[t],test_end=dates[t+48],**future_hits))
        replay.append(dict(train_first=dates[t-49],train_last=dates[t-1],test_day=dates[t],
            fixed_width_score_upper=float(bands[8][1][7]),positive_scores_train=int(sum(f[t-49:t,7]>0)),
            realized_simple_return_pct=-x[t],hit=int(x[t]>=2)))
    with (P/'score_replay.csv').open('w',newline='') as dest:
        wr=csv.DictWriter(dest,fieldnames=list(replay[0]));wr.writeheader();wr.writerows(replay)
    with (P/'adjacent_windows.csv').open('w',newline='') as dest:
        wr=csv.DictWriter(dest,fieldnames=list(forward[0]));wr.writeheader();wr.writerows(forward)
    def future_summary(pairs):
        keys=('six','joint7','old6_plus_direction','joint8')
        return dict(n=len(pairs),hits={k:sum(r[k] for r in pairs) for k in keys})
    def summary(rows):
        return dict(n=len(rows),events=sum(r['hit'] for r in rows),
            sum_score_caps=sum(r['fixed_width_score_upper'] for r in rows),
            zeros=sum(r['positive_scores_train']==0 for r in rows),
            caps_under_1pct=sum(r['fixed_width_score_upper']<.01 for r in rows),
            events_when_cap_under_1pct=sum(r['hit'] for r in rows if r['fixed_width_score_upper']<.01))
    return dict(finite_pool_returns=cut,finite_pool_windows=len(windows),finite_pool_counts=counts,
                adjacent_windows=future_summary(forward),disjoint_pairs=future_summary(forward[::98]),
                pre_original=summary([r for r in replay if r['test_day']<='2026-09-07']),
                after_old_study=summary([r for r in replay if r['test_day']>'2026-11-25']))


if __name__=='__main__':
    w=weights();sim=simulations(w);hist=history(w)
    out=dict(simulations=sim,fund_history=hist,algorithm={'n':49,'block':5,'B':4000,'seed':245741,'nominal':.95})
    (P/'coverage_new.json').write_text(json.dumps(out,indent=2))
    for k,v in sim.items():print(k,v['counts'],v['true_event'])
    print(hist)
