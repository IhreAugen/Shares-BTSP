"""Known joint laws: explicit population moments and conditional next-day risks."""
import csv
import json
import math

from panel import P, N, weights, np, raw, box, envelope, in_box, project, save
from relaxation import PairedPSD,Dual
from coverage import normal_truth
from scipy.special import ndtr
from scipy.stats import binomtest

SLOPE=.945
NOISE_RATIO=.01
THRESHOLD=-100*math.log(.98)
TRIALS=1000


def gaussian_features(m,s):
    """Moments of 100*(1-exp(-U/100)), U Gaussian in log percentage points."""
    log_mean=-m/100+s*s/20000
    mean=-100*math.expm1(log_mean)
    gross=100*math.exp(log_mean)
    d=math.expm1(s*s/10000)
    q=d+1
    var=gross**2*d
    skew=-gross**3*d**2*(q+2)
    fourth=var**2*(q**4+2*q**3+3*q**2-3)
    threshold=-100*math.log(.99)
    def trunc(k):
        return math.exp(-k*m/100+k*k*s*s/20000)*ndtr((m-k*s*s/100-threshold)/s)
    p0,p1,p2=[trunc(k) for k in range(3)]
    hinge=99*p0-100*p1
    hinge2=99**2*p0-19800*p1+10000*p2
    return np.array([mean,mean**2+var,mean**3+3*mean*var+skew,
                    mean**4+6*mean**2*var+4*mean*skew+fourth,hinge,hinge2,hinge2-.5*hinge])


def population(mu,mv,s,ratio=NOISE_RATIO):
    sv=s*math.sqrt(1-ratio**2)/SLOPE
    cov=SLOPE*sv**2
    vector=np.r_[gaussian_features(mu,s),mu,mu**2+s*s,mv,mv**2+sv**2,mu*mv+cov,
                 gaussian_features(mv,sv)]
    return project(vector),float(ndtr((mu-THRESHOLD)/s))


def check_truths():
    discrepancies=[]
    for m,s in [(0,.7),(0,2.8),(.2,1.4),(.35,.7*math.sqrt(.84)),(-.47,.7*math.sqrt(.84))]:
        for ratio in [1,math.sqrt(1-NOISE_RATIO**2)/SLOPE]:
            expected,err=normal_truth(-m*ratio/100,s*ratio/100)
            discrepancies.extend([float(np.max(abs(gaussian_features(m*ratio,s*ratio)[:6]-expected))),float(err)])
    assert max(discrepancies)<1e-9
    return max(discrepancies)


def simulated(seed,stationary):
    # Keep the original study's fund shocks; ETF adds an independent innovation.
    rng=np.random.default_rng(seed)
    z=rng.standard_normal((TRIALS,N))
    scale=np.where(rng.random(z.shape)<.03,4,1) if stationary=='mixture' else 1.
    w=rng.standard_normal(z.shape)
    if stationary=='ar1':
        for shocks in (z,w):
            for col in range(1,N):
                shocks[:,col]=.4*shocks[:,col-1]+math.sqrt(.84)*shocks[:,col]
    u=-.7*z*scale
    v=((1-NOISE_RATIO**2)*u+.7*math.sqrt(1-NOISE_RATIO**2)*NOISE_RATIO*w*scale)/SLOPE
    return zip(u,v)


def evaluate(band,old,truth,cap,psd):
    vector,prob=truth
    ok=in_box(vector,band)
    return dict(full=int(ok.all()),fund7=int(in_box(vector[:7],old).all()),
                fund7_projected=int(ok[:7].all()),both_log_and_fit=int(ok[7:15].all()),
                coef_a=int(ok[12]),coef_b=int(ok[13]),noise=int(ok[14]),etf7=int(ok[15:].all()),
                true_p=prob,certified_cap=cap,cap_below_truth=int(cap<prob),
                psd_value=psd,psd_below_truth=int(psd<prob) if psd is not None else None)


def summarize(rows):
    keys=['full','fund7','fund7_projected','both_log_and_fit','coef_a','coef_b','noise','etf7','cap_below_truth']
    result={k:sum(r[k] for r in rows) for k in keys}
    result['n']=len(rows)
    cases=[r for r in rows if r['psd_value'] is not None]
    result['numeric_completed']=len(cases)
    result['psd_below_truth']=sum(r['psd_below_truth'] for r in cases)
    result['caps_below_one_pct']=sum(int(r['certified_cap']<.01) for r in rows)
    result['average_cap']=float(np.mean([r['certified_cap'] for r in rows]))
    result['average_true_p']=float(np.mean([r['true_p'] for r in rows]))
    for k in ['full','cap_below_truth']:
        ci=binomtest(result[k],len(rows)).proportion_ci(.95,method='exact')
        result[k+'_MC95']=[ci.low,ci.high]
    return result


def run():
    checks=check_truths()
    base,p=population(0,0,.7)
    wide,pw=population(0,0,2.8)
    mix=(.97*base+.03*wide,.97*p+.03*pw)
    targets={'iid':(base,p),'ar1':(base,p),'mixture':mix,
             'shift':population(.2,.2/SLOPE,1.4),'noise_shift':population(0,0,.7,.03)}
    stats={k:[] for k in [*targets,'ar1_conditional']}
    wt=weights()
    solver,dual=PairedPSD(),Dual(True)
    logs=[]
    for scenario,seed in zip(['iid','ar1','mixture'],np.random.SeedSequence(20261125).spawn(3)):
        for trial,(u,v) in enumerate(simulated(seed,scenario)):
            f=raw(-100*np.expm1(-u/100),-100*np.expm1(-v/100))
            _,_,_,band,_,old=box(f,wt)
            band=envelope(band)
            old=envelope(old)
            # If E[H^2] is zero to rounding precision the elementary cap already suffices.
            if band[5,1]<=2e-12:
                cap=band[5,1]
                numeric=None
                kind='elementary_zero_hinge'
            else:
                cert=dual.upper(band)
                cap=cert['upper']
                result=solver.solve(band)
                numeric=result['value']
                kind=cert['kind']
                if (result['status']!='optimal' or result['logs'] or cert['logs'] or numeric is None or
                    numeric>cap+1e-6 or numeric< -1e-6 or result['max_band_violation']>1e-6):
                    logs.append(dict(scenario=scenario,trial=trial,cap=cap,certificate_messages=cert['logs'],**result))
            cases={scenario:targets[scenario]}
            if scenario=='iid':
                cases.update(shift=targets['shift'],noise_shift=targets['noise_shift'])
            elif scenario=='ar1':
                cases['ar1_conditional']=population(.4*u[-1],.4*v[-1],.7*math.sqrt(.84))
            for label,truth in cases.items():
                r=evaluate(band,old,truth,cap,numeric)
                assert not (r['full'] and r['cap_below_truth'])
                stats[label].append(dict(scenario=label,trial=trial,method=kind,**r))
        summary={k:summarize(rows) for k,rows in stats.items() if rows}
        save('coverage.json',dict(seed=20261125,analytic_check_max_error=checks,counts=summary,
             stationary_vectors={k:m.tolist() for k,(m,_) in targets.items()},diagnostics=logs))
        print(scenario,summary[scenario],len(logs),flush=True)
    with (P/'coverage_trials.csv').open('w',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=list(stats['iid'][0]))
        writer.writeheader()
        for rows in stats.values():writer.writerows(rows)


if __name__=='__main__':run()
