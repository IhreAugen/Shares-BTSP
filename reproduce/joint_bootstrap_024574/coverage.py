"""Joint (all-six) coverage against known model moments and finite historical targets."""
import csv
import json
import math
import time
from fractions import Fraction as F

from six_bootstrap import P, N, B, BLOCK, SEED, NAMES, features, joint_box, load_daily, weights, np
import mpmath as mp
from scipy.integrate import quad
from scipy.stats import binomtest

TRIALS = 1000
SIGMA = .007


def normal_truth(mu,sigma):
    """Lognormal simple returns; truncated exponential moments give the two hinges."""
    with mp.workdps(65):
        m,s=mp.mpf(str(mu)),mp.mpf(str(sigma))
        g=mp.log(mp.mpf('.99'))
        def ex(j):
            return mp.exp(j*m+j*j*s*s/2)
        def phi(x):
            return mp.erfc(-x/mp.sqrt(2))/2
        raw=[100**k*sum(math.comb(k,j)*(-1)**j*ex(j) for j in range(k+1)) for k in range(1,5)]
        hinge=[sum(math.comb(k,j)*99**(k-j)*(-100)**j*ex(j)*phi((g-m-j*s*s)/s)
                   for j in range(k+1)) for k in (1,2)]
    out=np.asarray(raw+hinge,dtype=float)
    # Independent integration in standard-normal coordinates, with the hinge breakpoint split.
    knot=(math.log(.99)-mu)/sigma
    def integrate(j):
        def integrand(z):
            x=-100*math.expm1(mu+sigma*z)
            val=x**(j+1) if j<4 else max(0,x-1)**(j-3)
            return val*math.exp(-z*z/2)/math.sqrt(2*math.pi)
        return quad(integrand,-14,14,points=[knot],epsabs=1e-12)[0]
    error=max(abs(out[j]-integrate(j)) for j in range(6))
    assert error < 1e-10
    return out,error


def summarize(hits):
    hit=np.array(hits,dtype=bool)
    together=hit.all(axis=1)
    ci=binomtest(int(together.sum()),len(together)).proportion_ci(.95,method='exact')
    return dict(n=len(together),joint_hits=int(together.sum()),rate=float(together.mean()),
                individual_hits=hit.sum(axis=0).astype(int).tolist(),
                independent_outer_MC95=[ci.low,ci.high])


def simulated(w):
    normal,e1=normal_truth(0,SIGMA)
    large,e2=normal_truth(0,4*SIGMA)
    shifted,e3=normal_truth(-.002,.014)
    targets={'iid':normal,'ar1':normal,'mixture':.97*normal+.03*large,
             'post_training_shift':shifted}
    rngs=np.random.SeedSequence(20261125).spawn(3)
    out={}
    for scenario,seq in zip(('iid','ar1','mixture'),rngs):
        rng=np.random.default_rng(seq)
        z=rng.standard_normal((TRIALS,N))
        if scenario=='ar1':
            for t in range(1,N):
                z[:,t]=.4*z[:,t-1]+math.sqrt(1-.4**2)*z[:,t]
        elif scenario=='mixture':
            z*=np.where(rng.random(z.shape)<.03,4,1)
        loss=-100*np.expm1(SIGMA*z)
        hits=[]
        future=[]
        for f in features(loss):
            _,_,_,lo,hi=joint_box(f,w)
            hits.append((lo<=targets[scenario]) & (targets[scenario]<=hi))
            if scenario=='iid':
                future.append((lo<=shifted)&(shifted<=hi))
        out[scenario]=summarize(hits)
        if future:
            out['post_training_shift']=summarize(future)
    return out,{k:v.tolist() for k,v in targets.items()},max(e1,e2,e3)


def actual_history(w):
    nav,loss=load_daily()
    dates=[r['date'] for r in nav]
    last=dates.index('2026-09-07')
    pool=loss[:last]  # ends before the first of the original 49 test-window returns
    exact_features=[(v,v**2,v**3,v**4,max(v-1,0),max(v-1,0)**2) for v in pool]
    target=[sum(z,F(0))/len(pool) for z in zip(*exact_features)]
    target_float=np.asarray(target,dtype=float)
    f=features(loss)
    ranges=[]
    details=[]
    for i in range(len(loss)-N+1):
        _,_,_,lo,hi=joint_box(f[i:i+N],w)
        ranges.append((lo,hi))
        if i+N<=last:
            hit=(lo<=target_float)&(target_float<=hi)
            details.append(dict(train_start=dates[i],train_end=dates[i+N],all_six=int(hit.all()),
                                missed='|'.join(name for name,y in zip(NAMES,hit) if not y)))
    with (P/'historical_window_coverage.csv').open('w',newline='') as dest:
        writer=csv.DictWriter(dest,fieldnames=list(details[0]))
        writer.writeheader()
        writer.writerows(details)
    # Direct chronological check: future empirical moments are noisy proxies for future population moments.
    paired=[]
    for i,(lo,hi) in enumerate(ranges[:len(loss)-2*N+1]):
        actual=f[i+N:i+2*N].mean(axis=0)
        hit=(lo<=actual)&(actual<=hi)
        paired.append(dict(train_start=dates[i],train_end=dates[i+N],future_end=dates[i+2*N],
                           all_six=int(hit.all()),missed='|'.join(name for name,y in zip(NAMES,hit) if not y)))
    with (P/'future_window_diagnostic.csv').open('w',newline='') as dest:
        writer=csv.DictWriter(dest,fieldnames=list(paired[0]))
        writer.writeheader()
        writer.writerows(paired)
    def counts(rows):
        return dict(windows=len(rows),hits=sum(r['all_six'] for r in rows),
                    rate=sum(r['all_six'] for r in rows)/len(rows))
    return dict(prior_pool=dict(start=dates[0],end=dates[last],n=len(pool),
                target_exact=list(map(str,target)),**counts(details)),
                paired_future_49=counts(paired),
                every_49th_pair=counts(paired[::N]),
                every_98th_pair_disjoint_train_and_test=counts(paired[::2*N]))


def run():
    start_cpu=time.process_time()
    w=weights()
    sim,truth,error=simulated(w)
    history=actual_history(w)
    result=dict(n=N,draws=B,block=BLOCK,seed=SEED,outer_seed=20261125,
                fixed_bootstrap_weight_matrix_across_windows=True,models=sim,true_six=truth,
                analytic_vs_quadrature_max_error=error,history=history)
    (P/'coverage.json').write_text(json.dumps(result,indent=2))
    print({k:(v['joint_hits'],v['n'],v['independent_outer_MC95']) for k,v in sim.items()})
    print({k:(v['hits'],v['windows']) for k,v in history.items()})
    print('Coverage CPU seconds',round(time.process_time()-start_cpu,2),flush=True)


if __name__=='__main__':
    run()
