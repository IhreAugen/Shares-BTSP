"""Supplementary checks: NAV rounding uncertainty and direct tail-bound coverage.

Rounding model is hypothetical (nearest 4-decimal underlying NAV); published
NAV itself is the fixed input to the main audit. No new forecast assumptions.
"""
import importlib
import csv
import json
import warnings
from fractions import Fraction as F
from math import comb
from pathlib import Path
import numpy as np
from scipy.special import ndtr
from scipy.stats import beta
from stat_utils import confidence_boxes, horizon
from moment_sdp import candidate, rational_certificate, outward_box

P=Path(__file__).resolve().parent
data=importlib.import_module('02_recompute');st=importlib.import_module('04_statistics')


def rounding():
    a=data.load_nav();v=[F(z['nav']) for z in a];e=F(1,20000);out=[]
    for h in (1,5):
        scale=F(st.SCALE[h]);pairs=[(100*((v[i+h]-e)/(v[i]+e)-1)/scale,100*((v[i+h]+e)/(v[i]-e)-1)/scale) for i in range(len(v)-h)]
        box=[]
        for k in range(1,5):
            vals=[(min([lo**k,hi**k]+([0] if k%2==0 and lo<=0<=hi else [])),max(lo**k,hi**k)) for lo,hi in pairs]
            box.append(tuple(sum(r[j] for r in vals)/len(vals) for j in (0,1)))
        for c0 in data.THRESHOLD[h]:
            c=c0/scale;amb=[{'start':a[i]['date'],'end':a[i+h]['date'],'return_pct_range':[float(x*scale),float(y*scale)]} for i,(x,y) in enumerate(pairs) if x<=c<y]
            certs={}
            for degree in (2,4):
                p,_,_=candidate(degree//2,c,-1,box=box);certs[str(degree)]=rational_certificate(p,c,-1,box=box)
            out.append({'h':h,'threshold_pct':float(c0),'certain_event_count':sum(y<=c for x,y in pairs),'possible_event_count':sum(x<=c for x,y in pairs),'ambiguous':amb,
                        'upper2':certs['2']['certified_upper'],'upper4':min(c['certified_upper'] for c in certs.values()),'certificates':certs,'box':[[str(x),str(y)] for x,y in box]})
    (P/'06_nav_rounding_sensitivity.json').write_text(json.dumps(out,indent=2))
    print('rounding complete',flush=True)


def true_tail(s,h,c):
    sig=.007; logc=np.log1p(float(c)/100)
    if s=='iid_normal':return float(ndtr(logc/(sig*np.sqrt(h))))
    if s=='ar1_phi04':
        v=sig**2*(h+2*sum((h-j)*.4**j for j in range(1,h)))
        return float(ndtr(logc/np.sqrt(v)))
    if s=='iid_rare_volatility':
        return float(sum(comb(h,k)*.03**k*.97**(h-k)*ndtr(logc/(sig*np.sqrt(h+15*k))) for k in range(h+1)))
    if s=='break_after_training':return float(ndtr((logc+.002*h)/(.014*np.sqrt(h))))
    raise ValueError(s)


def stress():
    # Direct upper-bound coverage is not the same as moment-box coverage.
    scenarios=['iid_normal','ar1_phi04','iid_rare_volatility','break_after_training'];M=150;B=499
    rows=[]; results=[]; errors=[]
    for si,s in enumerate(scenarios):
        rng=np.random.default_rng(414246+si)
        for rep in range(M):
            logs=st.simulated_logs(s,rng)
            for h in (1,5):
                c0=data.THRESHOLD[h][-1];c=c0/F(st.SCALE[h]);tx=true_tail(s,h,c0);x=horizon(logs,h,st.SCALE[h]);
                try:
                    boot=confidence_boxes(x,st.BLOCK[h],B,rng,alpha=.025);box=outward_box(boot['simultaneous'])
                    solver='CLARABEL'; first_error=''
                    try:p,_,_=candidate(2,c,-1,box=box,solver=solver)
                    except Exception as exc:
                        first_error=repr(exc);solver='SCS';p,_,_=candidate(2,c,-1,box=box,solver=solver)
                        errors.append({'scenario':s,'rep':rep,'h':h,'initial_error':first_error,'recovered_with':solver})
                    cert=rational_certificate(p,c,-1,box=box)
                    u=cert['certified_upper'];rows.append({'scenario':s,'rep':rep,'h':h,'true_probability':tx,'certified_upper':u,'covers':int(u>=tx),
                                  'solver':solver,'coeff_rational':cert['coeff_rational'],'objective_exact':cert['objective_exact'],
                                  'box':[[str(a),str(b)] for a,b in box]})
                except Exception as exc:errors.append({'scenario':s,'rep':rep,'h':h,'error':repr(exc)})
        for h in (1,5):
            r=[v for v in rows if v['scenario']==s and v['h']==h]; n=len(r);count=sum(z['covers'] for z in r);cover=count/n
            # Exact binomial interval quantifies Monte Carlo uncertainty only;
            # the independent simulation trials are not real market samples.
            cl=0 if count==0 else beta.ppf(.025,count,n-count+1);cu=1 if count==n else beta.ppf(.975,count+1,n-count)
            results.append({'scenario':s,'h':h,'outer_reps':n,'B':B,'true_probability':r[0]['true_probability'],'coverage':cover,
                            'mc_exact_binomial95_lower':float(cl),'mc_exact_binomial95_upper':float(cu),
                            'coverage_mc_se':float(np.sqrt(cover*(1-cover)/n)),'average_upper':float(np.mean([z['certified_upper'] for z in r])),'min_upper':min(z['certified_upper'] for z in r)})
        st.csv_out('06_direct_tail_coverage.csv',results);st.csv_out('06_direct_tail_trials.csv',rows)
        (P/'06_errors.json').write_text(json.dumps(errors,indent=2));print('direct tail',s,flush=True)


if __name__=='__main__':
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter('always')
        try:rounding();stress()
        finally:(P/'06_warnings.txt').write_text('\n'.join(f'{w.category.__name__}: {w.message}' for w in captured))
