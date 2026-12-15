"""Independent numerical checks. No forecasting or evaluation routines imported."""
import csv,json
from fractions import Fraction
from common import np,P,SEED,save
from dataset import EQUITIES,SECTORS,MARKET,FUND,LAGS,HORIZONS,matrix,universe

def table(name):
    with (P/name).open() as fp:return list(csv.DictReader(fp))

def jsonfile(name):
    return json.loads((P/name).read_text())

def check_edges(d,p):
    # Rebuild the dated stack directly with differences of raw adjusted levels.
    price=matrix(p,SECTORS+EQUITIES+[MARKET])
    good=np.isfinite(price).all(1)
    ids=[t for t in range(1,len(d)-20) if d[t]>='20240101' and good[t-1:t+21].all()]
    r=np.diff(price,axis=0)*100/price[:-1]
    x=np.array([np.r_[r[t-1,-1],r[np.array([0]+LAGS)+t-1,:40].ravel()] for t in ids])
    gram=np.corrcoef(x.T)
    err=float(abs(gram-np.load(P/'gram_holdout.npy')).max())
    assert err<1e-10
    rows=table('links_by_delay.csv')
    assert len(rows)==5400
    discrepancy=0.
    for row in rows:
        i=1+SECTORS.index(row['sector'])
        j=11+EQUITIES.index(row['stock'])
        offset=40*(1+LAGS.index(int(row['lag'])))
        def partial(a,b):
            # Independent inverse-correlation identity controlling market and target.
            ii=[a,b+offset,0,b]
            precision=np.linalg.inv(gram[np.ix_(ii,ii)])
            return -precision[0,1]/np.sqrt(precision[0,0]*precision[1,1])
        u,v=partial(i,j),partial(j,i)
        ref={'sector_first':u,'stock_first':v,'difference':u-v}[row['direction']]
        discrepancy=max(discrepancy,abs(ref-float(row['holdout'])))
    assert discrepancy<1e-10
    from edges import resample_weights
    ok=np.isin(np.arange(np.searchsorted(d,'20240101'),len(d)-20),ids)
    weights=resample_weights(ok,20)[:20]
    starts=np.random.default_rng(SEED).integers(len(ok),size=(20,(len(ok)+19)//20))
    ix=((starts[:,:,None]+np.arange(20))%len(ok)).reshape(20,-1)[:,:len(ok)]
    counts=np.array([np.bincount(i,minlength=len(ok))[ok] for i in ix])
    assert np.allclose(weights,counts/counts.sum(1,keepdims=True),atol=1e-14,rtol=0)
    return dict(holdout_rows=len(ids),cells=len(rows),max_gram_error=err,
                max_partial_error=float(discrepancy),literal_block_draws=20)

def toy():
    from edges import stack,direction
    rng=np.random.default_rng(63719)
    n=1800
    d=np.array(['20250101']*n)
    series=rng.normal(size=(n,41))
    series[5:,10]=.75*series[:-5,0]+.25*series[5:,10]
    price=100*np.exp(np.cumsum(series/100,axis=0))
    p=dict(zip(SECTORS+EQUITIES+[MARKET],price.T))
    x,_,_=stack(d,p,'holdout')
    forward=direction(x,0,10)[0]
    back=direction(x,10,0)[0]
    assert LAGS[np.argmax(abs(forward))]==5 and forward[3]>.9 and max(abs(back))<.1
    return dict(lags=LAGS,sector_to_stock=forward.tolist(),reverse=back.tolist())

def manual_features(price,indices,kind):
    # Construct literal windows. Final included observation is always the signal close.
    window=price[indices[:,None]-np.arange(20,-1,-1)]
    if kind=='lag':
        m=np.array(LAGS)
        f=(window[:,21-m]-window[:,20-m])/window[:,20-m]*100
        return f.transpose(0,2,1).reshape(len(indices),-1)
    if kind=='qlib':
        out=[]
        for h in [5,20]:
            w=window[:,-h:]
            mean=w.mean(1)
            sd=np.sqrt(((w-mean[:,None])**2).sum(1)/(h-1))
            out.extend([window[:,-1-h]/window[:,-1],mean/window[:,-1],sd/window[:,-1]])
        return np.stack(out,axis=2).reshape(len(indices),-1)
    raise KeyError(kind)

def independent_regressor(price,train,signals,h,kind):
    data=manual_features(price,np.r_[train,signals],kind)
    m=len(train)
    past=data[:m]
    sd=past.std(0)
    z=(data-past.mean(0))/np.where(sd>1e-12,sd,1)
    ret=100*(price[train+h,0]-price[train,0])/price[train,0]
    k=z.shape[1]
    aug=np.vstack((z[:m],np.sqrt(m)*np.eye(k)))
    beta=np.linalg.lstsq(aug,np.r_[ret-ret.mean(),np.zeros(k)],rcond=None)[0]
    return ret.mean()+z[m:]@beta

def check_fund(d,p):
    rows=table('fund_daily.csv')
    raw={r['day'].replace('-',''):Fraction(r['fund_return']) for r in table('raw/daily.csv')}
    scores=jsonfile('fund_scores.json')
    prices=matrix(p,FUND)
    start=np.flatnonzero(np.isfinite(prices[:,0]))[0]
    mapping={day:i for i,day in enumerate(d)}
    worst=0.
    labels=0
    for h in HORIZONS:
        output=[r for r in rows if int(r['h'])==h]
        first=start+20+125+h
        assert [r['day'] for r in output]==list(d[first:])
        for t,r in enumerate(output,first):
            assert mapping[r['last']]<=mapping[r['fit']]<=t
            if t+h<len(d):
                gross=Fraction(1)
                for j in range(1,h+1):gross*=1+raw[d[t+j]]
                assert abs(float(100*(gross-1))-float(r['actual']))<1e-10 and d[t+h]==r['end']
                labels+=1
            else:assert r['actual']==r['end']==''
        for origin in range(first,len(d),5):
            train=np.arange(origin-h-125,origin-h+1)
            signals=np.arange(origin,min(origin+5,len(d)))
            for k in ['lag','qlib']:
                ref=independent_regressor(prices,train,signals,h,k)
                est=[float(output[i-first][k]) for i in signals]
                worst=max(worst,abs(ref-est).max())
        for k in ['lag','prior','qlib','prior_plus','buckets']:
            if k in ('prior_plus','buckets'):
                extra=[r for r in table('fund_extra.csv') if int(r['h'])==h]
                yhat=np.array([float(r[k]) for r in extra[:-h]])
            else:yhat=np.array([float(r[k]) for r in output[:-h]])
            y=np.array([float(r['actual']) for r in output[:-h]])
            stats=scores[str(h)]['models'][k]
            assert abs(np.corrcoef(yhat,y)[0,1]-stats['metrics']['corr'][0])<1e-10
            assert np.sum(np.sign(yhat)==np.sign(y))==stats['correct']
            assert abs(np.linalg.norm(y-yhat)/np.sqrt(len(y))-stats['metrics']['rmse_pp'][0])<1e-10
    assert worst<1e-8
    return dict(origins=len(rows),known_labels=labels,qr_or_svd_forecasts=2*len(rows),max_error_pp=float(worst))

def check_stocks(d,p):
    x=matrix(p,EQUITIES+SECTORS)
    truth=jsonfile('stock_scores.json')
    error=rank_error=0.
    fit_count=dates=0
    points=0
    for h in HORIZONS:
        a=np.load(P/f'stocks_{h}.npz')
        fits=np.flatnonzero(a['fit']>=0)
        assert (a['fit'][fits]<=fits).all() and (a['fit'][fits]>fits-5).all()
        dates+=len(fits)
        ok=np.isfinite(x).all(1)
        valid=np.array([t for t in range(20,len(d)-h) if ok[t-20:t+h+1].all()])
        for pos in np.linspace(0,len(fits)-1,9,dtype=int):
            t=fits[pos]
            origin=a['fit'][t]
            train=valid[valid+h<=origin][-252:]
            assert len(train)==252
            for j in [0,12,25,29]:
                prices=x[:,[j]+list(range(30,40))]
                for k in ['lag','qlib']:
                    v=independent_regressor(prices,train,np.array([t]),h,k)[0]
                    error=max(error,abs(a[k][t,j]-v))
                    fit_count+=1
        use=np.array([t for t in fits if t+h<len(d) and ok[t:t+h+1].all()
                      and ok[t-250] and ok[t-20]])
        expected=truth[str(h)]['actual']['all']
        assert len(use)==expected['n']
        y=100*(x[use+h,:30]-x[use,:30])/x[use,:30]
        assert abs(a['actual'][use]-y).max()<1e-10
        # Preserve exact ties from saved labels when re-ranking.
        def rank(w):
            left=w[:,:,None]
            right=w[:,None,:]
            return (left>right).sum(2)+.5*(left==right).sum(2)-w.shape[1]/2
        rb=rank(a['actual'][use])
        for k in ['lag','qlib','prior','now','own','roc5','rev20','mom12_1','alpha101']:
            sc=a[k][use]
            if k=='mom12_1':assert np.allclose(sc,x[use-20,:30]/x[use-250,:30]-1)
            ra=rank(sc)
            val=((ra*rb).sum(1)/np.linalg.norm(ra,axis=1)/np.linalg.norm(rb,axis=1)).mean()
            rank_error=max(rank_error,abs(val-expected['point'][k]['ic']))
            points+=len(use)
            if k=='lag':
                ordered=np.take_along_axis(y,np.argsort(sc,axis=1),axis=1)
                spread=100*(ordered[:,-6:].mean()-ordered[:,:6].mean())
                excess=100*(ordered[:,-6:].mean()-y.mean())
                assert abs(spread-expected['point'][k]['spread_bp'])<1e-9
                assert abs(excess-expected['point'][k]['excess_bp'])<1e-9
    assert error<1e-8 and rank_error<1e-10
    return dict(sample_fits=fit_count,dates_checked=dates,rank_ics=points,
                max_forecast_error_pp=float(error),max_ic_error=float(rank_error))

if __name__=='__main__':
    d,p,_=universe()
    results={}
    for key,check in [('edges',check_edges),('injected_lag',lambda d,p:toy()),
                      ('fund',check_fund),('stock',check_stocks)]:
        results[key]=check(d,p)
        print(key,results[key],flush=True)
        save('verification.json',results)
