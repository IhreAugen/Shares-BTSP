"""Reconstruct every clock and outcome from an independent missing-day count and date loop."""
from common import P,np,save
from assemble import read_panel,MARKET,SECTORS,EQUITIES,D,FUND
from fractions import Fraction
import csv,json,hashlib

SETS={'fund':['024574'],'stock':EQUITIES,'external':D}

def counts(missing,lo,hi):
    # Inclusive interval, clipped outside array. Caller handles insufficient lookback.
    n=len(missing)
    s=np.r_[0,np.cumsum(missing)]
    return s[np.minimum(n,hi+1)]-s[np.maximum(0,lo)]

def repeated(d,p):
    with (P/'szse_units.csv').open() as f:units={r['date']:int(r['units_rounded']) for r in csv.DictReader(f)}
    flow=np.full(len(d),np.nan)
    for i in range(1,len(d)):
        if d[i] in units and d[i-1] in units:
            flow[i]=float(100*(Fraction(units[d[i]],units[d[i-1]])-1))
    # Reconstruct every abnormal-return flag with a literal, trailing-only window.
    checked=0
    for code in [MARKET]+EQUITIES+SECTORS+D+['024574','159221']:
        r=100*np.diff(p[code])/p[code][:-1]
        state=p['shock_'+code]
        flags=np.full(len(d),np.nan)
        for i in range(61,len(d)):
            vals=r[i-61:i-1]
            known=vals[np.isfinite(vals)]
            if len(known)>=48 and np.isfinite(r[i-1]) and np.dot(known,known)>0:
                flags[i]=float(r[i-1]**2*len(known)>=2.25*np.dot(known,known))
        assert np.array_equal(flags,state,equal_nan=True),code
        checked+=int(np.isfinite(flags).sum())
    return flow,checked

def verify_clock(d,p,name,tag,h,f):
    base=f'{name}_{tag}_{h}'
    with np.load(P/(base+'.npz')) as model:tab=dict(model)
    assert np.array_equal(tab['date'],d) and list(tab['codes'])==SETS[name]
    codes=SETS[name]
    fund=name=='fund'
    prices=np.stack([p[k] for k in codes],axis=1)
    t=np.arange(len(d))
    idx={v:i for i,v in enumerate(d)}
    prices_ok=np.isfinite(np.stack([p[k] for k in (FUND if fund else codes+SECTORS)])).all(0)
    visible=(t>=20)&(counts(~prices_ok,t-20,t)==0)
    through=t if tag=='same_day' else t-1
    if tag!='reference':
        for code in ['159221'] if fund else codes:
            q=f if tag=='units' else p['f_'+code]
            for w in (1,5,20):
                miss=counts(~np.isfinite(q),through-w+1,through)
                visible&=(through>=w-1)&(miss<=(w//5 if tag=='partial' else 0))
        for j,code in enumerate(['159221'] if fund else codes):
            q=f if tag=='units' else p['f_'+code]
            assert np.allclose(tab['flow_latest'][visible,j],q[through[visible]],atol=2e-13,rtol=0)
    usable=(t+h<len(d))&(counts(~np.isfinite(prices).all(1),t,t+h)==0)
    labels=np.full_like(prices,np.nan)
    ii=t[usable]
    labels[ii]=100*(prices[ii+h]-prices[ii])/prices[ii]
    assert np.allclose(labels,tab['actual'],rtol=0,atol=1e-11,equal_nan=True)
    assert np.allclose(labels[1:],tab['delayed'][:-1],rtol=0,atol=1e-11,equal_nan=True)
    n=126 if fund else 252
    anchors=[]
    eligible=[]
    next_fit=None
    expected=np.full(len(d),-1)
    for i in range(h,len(d)):
        # Add an example only once its actual last observation has been seen.
        if usable[i-h] and visible[i-h]:eligible.append(i-h)
        if len(eligible)<n or (not fund and d[i]<'20210101'):continue
        if next_fit is None:next_fit=i
        if i==next_fit:
            targets=t[i:i+5][visible[i:i+5]]
            if len(targets):
                anchors.append((i,eligible[-n:],targets))
                expected[targets]=i
            next_fit+=5
    assert np.array_equal(expected,tab['fit'])
    with (P/(base+'_clock.csv')).open() as fp:records=list(csv.DictReader(fp))
    assert len(records)==len(anchors)
    count=0
    for rec,(i,train,signals) in zip(records,anchors):
        assert idx[rec['fit']]==i and list(map(int,rec['train_indices'].split()))==train
        assert rec['signals'].split('|')==list(d[signals])
        assert rec['train_start']==d[train[0]] and rec['label_end']==d[train[-1]+h]
        assert np.all(tab['first'][signals]==train[0]) and np.all(tab['last'][signals]==train[-1]+h)
        assert train[-1]+h<=i<=min(signals)
        count+=len(train)
    return dict(n_fits=len(anchors),training_rows=count,forecasts=int((expected>=0).sum()),
            max_label_error=float(np.nanmax(abs(labels-tab['actual']))))

def frozen():
    with (P/'fund_daily.csv').open() as f:raw=list(csv.DictReader(f))
    with (P/'previous_buckets.csv').open() as f:aux=list(csv.DictReader(f))
    old={h:dict(np.load(P/f'fund_reference_{h}.npz')) for h in [1,5,10,20]}
    errs=[]
    for x,y in zip(raw,aux,strict=True):
        h=int(x['h'])
        assert y['day']==x['day'] and y['h']==x['h']
        tab=old[h]
        t=int(np.searchsorted(tab['date'],x['day']))
        for k in ['prior','lag','qlib','buckets']:
            errs.append(abs(tab[k][t,0]-float((x if k in x else y)[k])))
    assert max(errs)<1e-10
    return dict(predictions=len(errs),max_abs_diff_pp=max(errs))

def run():
    d,p=read_panel()
    f,events=repeated(d,p)
    results={}
    for sample in SETS:
        for tag in ['strict','reference','same_day','partial','units']:
            if tag=='units' and sample!='fund' or tag=='reference' and sample=='external':continue
            for h in ([1,5,10,20] if sample!='external' and tag in ['reference','strict','units'] else [5]):
                results[f'{sample}_{tag}_{h}']=verify_clock(d,p,sample,tag,h,f)
    out={k:sum(v[k] for v in results.values()) for k in ['n_fits','training_rows','forecasts']}
    out.update(flags=events,frozen=frozen(),max_label_error=max(v['max_label_error'] for v in results.values()))
    print(out,flush=True)
    save('check_clock.json',dict(totals=out,panels=results))

if __name__=='__main__':run()
