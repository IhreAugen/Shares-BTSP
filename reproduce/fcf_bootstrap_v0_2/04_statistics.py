"""Audit joint coverage, overlap, block-length sensitivity and chronological OOS.

The statistical box is an approximate confidence procedure, not a theorem.
All simulated truths are calculated analytically and are independent of fund outputs.
"""
import csv
import datetime as dt
import importlib
import json
from math import comb
from fractions import Fraction as F
from pathlib import Path
import warnings
import numpy as np
import mpmath as mp
from scipy.stats import ks_2samp
from stat_utils import bootstrap_moments, boxes_from_boot, confidence_boxes, horizon
from moment_sdp import candidate, rational_certificate, outward_box

P=Path(__file__).resolve().parent
data=importlib.import_module('02_recompute')
SCALE={1:1,5:2}; BLOCK={1:5,5:10}
SENS={1:[1,3,5,8,10],5:[1,3,5,10,15]}
M=400; B_SIM=499; B_DATA=4000


def save_json(name, obj):
    (P/name).write_text(json.dumps(obj,indent=2))


def csv_out(name, rows):
    if not rows:return
    with (P/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)));w.writeheader();w.writerows(rows)


def upper(d,c,m=None,box=None):
    kw={'m':m} if m is not None else {'box':box}
    p,v,status=candidate(d,c,-1,**kw)
    q=rational_certificate(p,c,-1,**kw)
    return q['certified_upper'],q


def acf(x,maxlag=10):
    x=np.asarray(x,float); v=x-x.mean(); denom=v@v
    if denom==0:return [None]*maxlag
    return [float(v[k:]@v[:-k]/denom) for k in range(1,maxlag+1)]


def fund_diagnostics():
    rows=data.load_nav(); ans={}; sens=[]
    for h in (1,5):
        x=np.array(list(map(float,data.returns(rows,h))))/SCALE[h]; n=len(x)
        a=x[:n//2]; b=x[n//2:]; m=data.moments([v/F(SCALE[h]) for v in data.returns(rows,h)])
        ans[str(h)]={'n':n,'scale':SCALE[h], 'nonoverlap_max_from_49_daily':49//h,
            'means_split_normalized': [float(a.mean()),float(b.mean())], 'sd_split_normalized':[float(a.std()),float(b.std())],
            'moments_split':[(q[:,None]**np.arange(1,5)).mean(axis=0).tolist() for q in (a,b)],
            'acf_raw':acf(x), 'acf_powers':{str(k):acf(x**k) for k in range(1,5)},
            'ks_stat_descriptive':float(ks_2samp(a,b).statistic),
            'ks_p_not_reported':'Test assumes independent observations and is not used to establish stationarity.',
            'acf_log_returns':acf(np.log1p(x*SCALE[h]/100))}
        boot_sd={}
        for bl in SENS[h]:
            box=confidence_boxes(x,bl,B_DATA,np.random.default_rng(98232+h*100+bl),alpha=.025)
            boot_sd[bl]=box['bootstrap_sd']
            bounds=outward_box(box['simultaneous'])
            for threshold in (data.THRESHOLD[h][0], data.THRESHOLD[h][-1]):
                c=threshold/F(SCALE[h]); u2,p2=upper(1,c,box=bounds); u4,p4=upper(2,c,box=bounds)
                sens.append({'h':h,'block':bl,'threshold_pct':float(threshold),'upper2':u2,'upper4':min(u2,u4),
                             'joint_critical':box['critical'],'B':B_DATA,'sd_mean':box['bootstrap_sd'][0],
                             'sd_m4':box['bootstrap_sd'][3], 'cert2':p2['coeff_rational'],'cert4':p4['coeff_rational'],
                             'box':[[str(a),str(b)] for a,b in bounds]})
        ans[str(h)]['bootstrap_sd_all_moments_by_block']={str(k):v.tolist() for k,v in boot_sd.items()}
        ans[str(h)]['relative_ess_proxy_by_block']={str(k):(n*(boot_sd[1]/v)**2).tolist() for k,v in boot_sd.items()}
    save_json('04_fund_dependence.json',ans); csv_out('04_block_sensitivity.csv',sens)
    return ans


def normal_sum_moments(mu,var,scale):
    # Analytic moments of 100*(exp(S)-1)/scale under Gaussian S; high precision
    # avoids subtractive cancellation in the 4th raw moment.
    mp.mp.dps=60; mu=mp.mpf(str(mu)); var=mp.mpf(str(var)); sc=mp.mpf(scale)
    return np.array([float((100/sc)**k * sum((-1)**(k-j)*comb(k,j)*mp.exp(j*mu+j*j*var/2) for j in range(k+1))) for k in range(1,5)])


def truth(scenario,h):
    scale=SCALE[h]; sig=.007
    if scenario=='iid_normal':return normal_sum_moments(0,h*sig**2,scale)
    if scenario=='ar1_phi04':
        v=sig**2*(h+2*sum((h-j)*.4**j for j in range(1,h)))
        return normal_sum_moments(0,v,scale)
    if scenario=='iid_rare_volatility':
        return sum(comb(h,k)*(.03**k)*(.97**(h-k))*normal_sum_moments(0,((h-k)+16*k)*sig**2,scale) for k in range(h+1))
    # Target is explicitly the future higher-volatility, negatively shifted regime.
    if scenario in ('break_after_training','break_inside_training'):
        return normal_sum_moments(-.002*h,h*.014**2,scale)
    raise ValueError(scenario)


def simulated_logs(scenario,rng):
    n=49; sig=.007
    if scenario in ('iid_normal','break_after_training'):return rng.normal(0,sig,n)
    if scenario=='ar1_phi04':
        a=np.empty(n);a[0]=rng.normal(0,sig)
        for k in range(1,n):a[k]=.4*a[k-1]+rng.normal(0,sig*np.sqrt(1-.4**2))
        return a
    if scenario=='iid_rare_volatility':return rng.normal(0,sig*np.where(rng.random(n)<.03,4,1))
    if scenario=='break_inside_training':return np.r_[rng.normal(0,sig,25),rng.normal(-.002,.014,24)]
    raise ValueError(scenario)


def coverage_simulation():
    scenarios=['iid_normal','ar1_phi04','iid_rare_volatility','break_after_training','break_inside_training']
    configs=[(1,1),(3,5),(5,10),(8,15)]
    out=[]; truths={}
    for si,scenario in enumerate(scenarios):
        true={h:truth(scenario,h) for h in (1,5)}; truths[scenario]={str(h):v.tolist() for h,v in true.items()}
        tot={config:{'h1_marginal_all':0,'h5_marginal_all':0,'h1_marginal_individual':np.zeros(4),'h5_marginal_individual':np.zeros(4),
                   'h1_joint95':0,'h5_joint95':0,'h1_bonf95':0,'h5_bonf95':0,'joint8_marginal95':0,'joint8_joint975':0,'joint8_bonf975':0} for config in configs}
        rng=np.random.default_rng(241124+si*100)
        for rep in range(M):
            logs=simulated_logs(scenario,rng); xs={h:horizon(logs,h,SCALE[h]) for h in (1,5)}
            for config in configs:
                all_marg=[]; all_joint=[]; all_bonf=[]; acc=tot[config]
                for h,bl in zip((1,5),config):
                    ct,bt=bootstrap_moments(xs[h],bl,B_SIM,rng)
                    z95=boxes_from_boot(ct,bt,.05); z975=boxes_from_boot(ct,bt,.025)
                    def inside(box):return (true[h]>=box[:,0])&(true[h]<=box[:,1])
                    single=inside(z95['marginal']); marg=bool(single.all()); joint95=bool(inside(z95['simultaneous']).all())
                    bonf95=bool(inside(z95['bonferroni']).all()); joint975=bool(inside(z975['simultaneous']).all());bonf975=bool(inside(z975['bonferroni']).all())
                    acc[f'h{h}_marginal_individual']+=single;acc[f'h{h}_marginal_all']+=marg
                    acc[f'h{h}_joint95']+=joint95;acc[f'h{h}_bonf95']+=bonf95
                    all_marg.append(marg);all_joint.append(joint975);all_bonf.append(bonf975)
                acc['joint8_marginal95']+=all(all_marg);acc['joint8_joint975']+=all(all_joint);acc['joint8_bonf975']+=all(all_bonf)
        for config,acc in tot.items():
            row={'scenario':scenario,'b1':config[0],'b5':config[1],'outer_reps':M,'bootstrap_reps':B_SIM}
            for k,v in acc.items():
                if isinstance(v,np.ndarray):
                    row.update({f'{k}_{j+1}':float(a/M) for j,a in enumerate(v)})
                else:row[k]=v/M
            row['mc_se_joint8_joint975']=float(np.sqrt(row['joint8_joint975']*(1-row['joint8_joint975'])/M));out.append(row)
        csv_out('04_coverage_simulation.csv',out);save_json('04_simulation_truth.json',truths)
        print('coverage completed',scenario,flush=True)
    return out


def pseudo_oos():
    """Chronological replay on official history (no future data beyond 2026-11-23).

    Use post-dividend NAVs; 50 training NAVs, then 5 test intervals. Refit every
    5 trading days; 5-day events nonoverlap. Evaluate only prespecified tails.
    """
    rows=[r for r in data.load_nav('nav_official_full_to_20261123.csv') if r['date']>='2026-02-13']
    # Ensure there is no later change to cumulative/unit offset.
    assert len({F(r['cumulative_nav'])-F(r['nav']) for r in rows})==1
    # Exchange calendar (SSE 2026 annual closure list). Validate the longer
    # sample separately before interpreting five trading-day horizons.
    closure=[('2026-02-15','2026-02-23'),('2026-04-04','2026-04-06'),('2026-05-01','2026-05-05'),('2026-06-19','2026-06-21'),('2026-09-25','2026-09-27'),('2026-10-01','2026-10-07')]
    start=dt.date.fromisoformat(rows[0]['date']);end=dt.date.fromisoformat(rows[-1]['date']);expected=[];cur=start
    while cur<=end:
        s=cur.isoformat()
        if cur.weekday()<5 and not any(a<=s<=b for a,b in closure):expected.append(s)
        cur+=dt.timedelta(days=1)
    assert expected==[r['date'] for r in rows]
    out=[]; checks=[]; certs=[]
    for origin in range(49,len(rows)-5,5):
        train=rows[origin-49:origin+1]; test=rows[origin:origin+6]
        assert train[-1]['date']==test[0]['date']; assert train[0]['date']<test[0]['date']<test[-1]['date']
        for h in (1,5):
            c0=data.THRESHOLD[h][-1]; c=c0/F(SCALE[h]); train_x=[v/F(SCALE[h]) for v in data.returns(train,h)]; m=data.moments(train_x)
            boot=confidence_boxes(train_x,BLOCK[h],B_DATA,np.random.default_rng(784900+origin*10+h),.025)
            box=outward_box(boot['simultaneous'])
            u2,p2=upper(1,c,m=m);u4,p4=upper(2,c,m=m)
            r2,q2=upper(1,c,box=box);r4,q4=upper(2,c,box=box)
            certs.append({'origin':train[-1]['date'],'h':h,'threshold_pct':float(c0),'train_start':train[0]['date'],
                          'box':[[str(lo),str(hi)] for lo,hi in box],'fixed2':p2,'fixed4':p4,'joint2':q2,'joint4':q4})
            future=data.returns(test,h)
            for j,ret in enumerate(future):
                out.append({'h':h,'train_start':train[0]['date'],'train_end':train[-1]['date'],
                    'test_start':test[j]['date'],'test_end':test[j+h]['date'],'threshold_pct':float(c0),'event':int(ret<=c0),'future_return_pct':float(ret),
                    'fixed2':u2,'fixed4':min(u2,u4),'joint2':r2,'joint4':min(r2,r4),
                    'train_event_frequency':sum(v<=c for v in train_x)/len(train_x)})
        checks.append({'origin':rows[origin]['date'],'train_rows':len(train),'test_rows':len(test)})
        csv_out('04_pseudo_oos.csv',out)
        save_json('04_pseudo_oos_certificates.json',certs)
    summary={}
    for h in (1,5):
        r=[v for v in out if v['h']==h];n=len(r)
        summary[str(h)]={'n_events':n,'event_count':sum(v['event'] for v in r),'observed_frequency':sum(v['event'] for v in r)/n,
            'first_test':r[0]['test_start'],'last_test':r[-1]['test_end'],'n_origins':len(checks)}
        for k in ('fixed2','fixed4','joint2','joint4','train_event_frequency'):
            pred=np.array([v[k] for v in r]);events=np.array([v['event'] for v in r]);
            summary[str(h)][k]={'average':float(pred.mean()),'min':float(pred.min()),'max':float(pred.max()),
                'events_minus_sum_upper':float(events.sum()-pred.sum()),'number_event_when_bound_lt_005':int(np.sum((events==1)&(pred<.05)))}
        summary[str(h)]['interpretation']='No individual 0/1 outcome can falsify a probability upper bound. Aggregate diagnostics do not establish conditional calibration; rolling fits share training data.'
    save_json('04_pseudo_oos_summary.json',summary)
    save_json('04_pseudo_oos_data_checks.json',{'official_rows':len(rows),'expected_trading_days':len(expected),'no_gaps':True,'start':rows[0]['date'],'end':rows[-1]['date'],'calendar':'https://www.sse.com.cn/disclosure/dealinstruc/closed/'})
    return summary


def run():
    errors=[]; out={}
    for label, fn in [('fund_diagnostics',fund_diagnostics),('coverage_simulation',coverage_simulation),('pseudo_oos',pseudo_oos)]:
        try: out[label]=fn();print(label,'complete',flush=True)
        except Exception as exc:
            import traceback
            errors.append({'step':label,'error':repr(exc),'trace':traceback.format_exc()});print(errors[-1]['trace'],flush=True)
        save_json('04_errors.json',errors)
        save_json('04_summary.json',{'steps_completed':list(out),'errors':errors})


if __name__=='__main__':
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter('always')
        try: run()
        finally:(P/'04_warnings.txt').write_text('\n'.join(f'{w.category.__name__}: {w.message}' for w in captured))
