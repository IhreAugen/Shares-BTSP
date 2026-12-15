"""Test daily industry-stock leads by a simultaneous block-bootstrap influence band."""
from dataset import universe, EQUITIES, SECTORS, MARKET, LAGS, matrix, PLAN
from common import P, np, save, write, B, SEED, daily

BOUNDS={'discovery':('20170101','20210101'),'validation':('20210101','20240101'),
        'holdout':('20240101','20270101'),'post2020':('20210101','20270101')}
BOTH=SECTORS+EQUITIES
PAIRS=[(i,j) for i in range(10) for j in range(10,40)]
KEYS=[(i,j,h,side) for i,j in PAIRS for h in LAGS for side in ('sector_first','stock_first','difference')]

def stack(dates,prices,name):
    lo,hi=BOUNDS[name]
    levels=matrix(prices,BOTH+[MARKET])
    returns=daily(levels)
    # Current day's return plus all future daily returns must exist throughout.
    span=max(LAGS)
    calendar=np.flatnonzero((dates[:-span]>=lo)&(dates[span:]<hi))
    ok=np.lib.stride_tricks.sliding_window_view(np.isfinite(returns).all(1),span+1).all(1)[calendar]
    t=calendar[ok]
    rows=np.column_stack([returns[t,-1]]+[returns[t+d,:-1] for d in [0]+LAGS])
    return rows,calendar,ok

def covariance_details(x):
    z=(x-x.mean(0))/x.std(0)
    gram=z.T@z/len(x)
    vals=np.linalg.eigvalsh(gram)
    assert vals.min()>-1e-9
    return gram,dict(dimension=len(gram),minimum_eigenvalue=float(vals.min()),
                     maximum_eigenvalue=float(vals.max()),numerical_rank=int((vals>1e-8).sum()))

def direction(x,i,j):
    # Orthogonal projection against today's market and the target's own daily return.
    response=np.array([1+40*d+j for d in range(1,len(LAGS)+1)])
    controls=np.column_stack((np.ones(len(x)),x[:,0],x[:,1+j]))
    block=x[:,np.r_[1+i,response]]
    residual=block-controls@np.linalg.solve(controls.T@controls,controls.T@block)
    residual/=np.sqrt(np.mean(residual**2,axis=0))
    u,v=residual[:,:1],residual[:,1:]
    rho=(u*v).mean(0)
    # Least squares orthogonality removes the derivatives of both fitted slopes.
    influence=u*v-.5*rho*(u*u+v*v)
    assert np.max(abs(influence.mean(0)))<1e-10
    return rho,influence

def resample_weights(ok,length):
    # Exact counts of all circularly resampled daily origins, including calendar gaps.
    n=len(ok)
    nb=(n+length-1)//length
    starts=np.random.default_rng(SEED).integers(n,size=(B,nb))
    counts=np.zeros((B,n+1),dtype=np.int16)
    row=np.arange(B)[:,None]
    ends=starts+length
    ends[:,-1]-=nb*length-n
    np.add.at(counts,(row,starts),1)
    np.add.at(counts,(row,ends%n),-1)
    counts[:,0]+=(ends>=n).sum(1).astype(np.int16)
    w=np.cumsum(counts[:,:n],axis=1,dtype=np.int16)
    assert np.all(w.sum(1)==n)
    w=np.ascontiguousarray(w[:,ok],dtype=float)
    w/=w.sum(1,keepdims=True)
    return w

def estimate(rows,ok,name):
    gram,details=covariance_details(rows)
    np.save(P/('gram_'+name+'.npy'),gram,allow_pickle=False)
    weights=resample_weights(ok,PLAN['block']) if name in ('holdout','post2020') else None
    max_t=np.zeros(B)
    rhos=[]
    ses=[]
    for start in range(0,len(PAIRS),12):
        scores=[]
        for i,j in PAIRS[start:start+12]:
            up,a=direction(rows,i,j)
            down,b=direction(rows,j,i)
            rhos.extend(np.stack((up,down,up-down),axis=-1).ravel())
            scores.append(np.stack((a,b,a-b),axis=-1).reshape(len(rows),-1))
        if weights is None:continue
        draws=weights@np.column_stack(scores)
        se=draws.std(0,ddof=1)
        ses.extend(se)
        max_t=np.maximum(max_t,np.abs(draws/se).max(1))
    rho=np.array(rhos)
    details.update(n=len(rows),possible=len(ok))
    if weights is None:return rho,details,{}
    q=float(np.quantile(max_t,.95,method='higher'))
    se=np.array(ses)
    adj=(1+B-np.searchsorted(np.sort(max_t),abs(rho)/se,side='left'))/(B+1)
    details['critical_95']=q
    return rho,details,{'se':se,'lo':rho-q*se,'hi':rho+q*se,'p_adj':adj}

def run():
    d,p,audit=universe()
    results={}
    info={}
    for name in BOUNDS:
        x,cal,ok=stack(d,p,name)
        rho,info[name],bands=estimate(x,ok,name)
        results[name]=rho
        info[name].update(first=d[cal[ok][0]],last=d[cal[ok][-1]])
        for k,v in bands.items():results[name+'_'+k]=v
        print(name,info[name],flush=True)
    rows=[]
    same=(results['discovery']*results['validation']>0)&(results['validation']*results['holdout']>0)
    for n,(i,j,h,side) in enumerate(KEYS):
        rows.append(dict(sector=BOTH[i],stock=BOTH[j],lag=h,direction=side,
               **{k:float(v[n]) for k,v in results.items()},same_sign=bool(same[n]),
               stable=bool(same[n] and results['holdout_p_adj'][n]<=.05)))
    write('links_by_delay.csv',rows)
    bylag=[]
    for side in ('sector_first','stock_first','difference'):
        for h in LAGS:
            group=[r for r in rows if r['direction']==side and r['lag']==h]
            most=max(group,key=lambda r:abs(r['discovery']))
            peak=max(group,key=lambda r:abs(r['holdout']))
            bylag.append(dict(direction=side,lag=h,n=len(group),all_same_sign=sum(r['same_sign'] for r in group),
                adjusted_hits=sum(r['holdout_p_adj']<=.05 for r in group),stable=sum(r['stable'] for r in group),
                median_abs=float(np.median([abs(r['holdout']) for r in group])),
                peak_sector=peak['sector'],peak_stock=peak['stock'],peak=peak['holdout'],
                discovery_sector=most['sector'],discovery_stock=most['stock'],discovery=most['discovery'],
                validation=most['validation'],holdout=most['holdout']))
    write('delay_summary.csv',bylag)
    for side in ['sector_first','stock_first','difference']:
        group=[r for r in rows if r['direction']==side]
        info[side]=dict(confirmed=sum(r['stable'] for r in group),
            adjusted_holdout=sum(r['holdout_p_adj']<=.05 for r in group),
            adjusted_post2020=sum(r['post2020_p_adj']<=.05 for r in group),
            max_discovery=max(group,key=lambda r:abs(r['discovery'])),
            max_holdout=max(group,key=lambda r:abs(r['holdout'])),
            min_p=min(group,key=lambda r:r['holdout_p_adj']))
        print(side,info[side]['confirmed'],info[side]['min_p'],flush=True)
    save('edges.json',info)

if __name__=='__main__':run()
