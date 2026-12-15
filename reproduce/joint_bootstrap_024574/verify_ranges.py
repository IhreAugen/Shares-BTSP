"""Literal block resampling and rational replay, independent of the fitted optimizer."""
import csv
import hashlib
import json
import os
import sys
from fractions import Fraction as F
from pathlib import Path

for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
P=Path(__file__).resolve().parent
PRIOR=P.parent/'joint_tail_024574'
sys.path.insert(0,str(PRIOR))
from verify import verify_poly


def basis(x):
    h=max(x-1,0)
    return [F(1),x,x**2,x**3,x**4,h,h**2]


def run():
    allfits=json.loads((P/'ranges.json').read_text())
    lock=json.loads((P/'preclose_lock.json').read_text())
    assert hashlib.sha256((P/'ranges.json').read_bytes()).hexdigest()==lock['ranges_sha256']
    assert hashlib.sha256((PRIOR/'nav.csv').read_bytes()).hexdigest()==lock['input_sha256']
    assert lock['locked_at']<'2026-11-25T15:00:00+08:00'
    with (PRIOR/'nav.csv').open() as f:
        rows=list(csv.DictReader(f))
    date=[r['date'] for r in rows]
    x=[-100*(F(b['cumulative_nav'])-F(a['cumulative_nav']))/F(a['nav']) for a,b in zip(rows,rows[1:])]
    nfit=0
    maxdelta=0.
    for day,group in allfits.items():
        end=date.index(day)
        sample=x[end-49:end]
        f=np.array([basis(v)[1:] for v in sample],dtype=float)
        for model in group['configs']:
            nfit+=1
            block=model['block']
            starts=np.random.default_rng(model['seed']).integers(49,size=(model['draws'],(49+block-1)//block))
            idx=np.concatenate([(starts[:,j,None]+np.arange(block))%49 for j in range(starts.shape[1])],axis=1)[:,:49]
            draws=f[idx].mean(axis=1)
            sd=np.std(draws,axis=0,ddof=1)
            q=np.sort(np.max(np.abs((draws-f.mean(axis=0))/sd),axis=1))[int(np.ceil(.95*(len(draws)-1)))]
            lo=f.mean(axis=0)-q*sd
            hi=f.mean(axis=0)+q*sd
            lo[[1,3,4,5]]=np.maximum(0,lo[[1,3,4,5]])
            bounds=[tuple(map(F,row)) for row in model['ranges']]
            delta=np.max(np.abs(np.array(bounds,dtype=float)-np.column_stack([lo,hi])))
            maxdelta=max(maxdelta,float(delta))
            assert delta<2.1e-12 and abs(q-model['critical'])<1e-10
            coeff=list(map(F,model['certificate']['coefficients']))
            assert verify_poly(coeff)
            upper=coeff[0]+sum(max(c*l,c*h) for c,(l,h) in zip(coeff[1:],bounds))
            assert upper==F(model['certificate']['upper_exact'])
            atom=list(map(F,model['witness']['nodes']))
            w=list(map(F,model['witness']['weights']))
            assert len(w)==len(atom) and min(w)>=0 and sum(w)==1
            m=[sum(a*y for a,y in zip(w,z)) for z in zip(*(basis(v) for v in atom))]
            assert all(l<=value<=h for (l,h),value in zip(bounds,m[1:]))
            achieved=sum(a for v,a in zip(atom,w) if v>=2)
            assert achieved==F(model['witness']['probability_exact'])==upper
    assert allfits[lock['cutoff']]['configs'][0]['certificate']['upper_exact']==lock['today_robust_exact']
    c=json.loads((P/'coverage.json').read_text())
    for key,file in [('prior_pool','historical_window_coverage.csv'),('paired_future_49','future_window_diagnostic.csv')]:
        with (P/file).open() as f:
            detail=list(csv.DictReader(f))
        assert len(detail)==c['history'][key]['windows']
        assert sum(int(z['all_six']) for z in detail)==c['history'][key]['hits']
    print('Literal bootstrap ranges, globally certified optimal upper bounds and matching atomic measures:',nfit)
    print('Maximum difference from outward-rounded ranges:',maxdelta)
    result=dict(literal_bootstrap_and_exact_optima=nfit,max_endpoint_error=maxdelta,
                primary_original_exact=lock['original_robust_exact'],primary_trade_date_exact=lock['today_robust_exact'],
                lock_input_hash_verified=True,historical_counts_match=True)
    (P/'verification.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    run()
