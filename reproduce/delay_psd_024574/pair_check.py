"""Missing-data sensitivity. Each matched pair uses its own contiguous window."""
from common import np,P,daily,save,write,B
from dataset import universe, matrix, SECTORS,EQUITIES,MARKET,LAGS
from edges import BOUNDS,PAIRS,KEYS,BOTH,resample_weights

def residual_corr(z,a,b):
    # Columns: market, sector, stock, later sector, later stock.
    x=np.column_stack((np.ones(len(z)),z[:,0],z[:,b]))
    uv=z[:,[a,b+2]]
    uv-=x@np.linalg.lstsq(x,uv,rcond=None)[0]
    uv/=uv.std(0)
    u,v=uv.T
    rho=(u*v).mean()
    return rho,u*v-rho*(u*u+v*v)/2

def local(d,p,name):
    lo,hi=BOUNDS[name]
    cal=np.flatnonzero((d>=lo)&(d<hi))
    r=daily(matrix(p,[MARKET]+BOTH))
    observed=[]
    nobs=[]
    test=name=='holdout'
    if test:
        w=resample_weights(np.ones(len(cal),dtype=bool),20)
        max_t=np.zeros(B)
        errors=[]
    for start in range(0,len(PAIRS),10):
        accum=[]
        for i,j in PAIRS[start:start+10]:
            series=r[:,[0,1+i,1+j]]
            finite=np.isfinite(series).all(1)
            for h in LAGS:
                eligible=np.lib.stride_tricks.sliding_window_view(finite,h+1).all(1)
                ok=eligible[cal[:-h]]
                t=cal[:-h][ok]
                z=np.column_stack((series[t],series[t+h,1:]))
                a,x=residual_corr(z,1,2)
                b,y=residual_corr(z,2,1)
                observed.extend((a,b,a-b))
                nobs.extend([len(z)]*3)
                if test:
                    score=np.zeros((len(cal),4))
                    score[t-cal[0]]=np.column_stack((np.ones(len(t)),x,y,x-y))
                    accum.append(score)
        if test:
            all_draws=(w@np.column_stack(accum)).reshape(B,-1,4)
            samples=(all_draws[:,:,1:]/all_draws[:,:,:1]).reshape(B,-1)
            se=samples.std(0,ddof=1)
            errors.extend(se)
            max_t=np.maximum(max_t,np.abs(samples/se).max(1))
    result={name:np.array(observed),name+'_n':np.array(nobs)}
    if test:
        threshold=np.quantile(max_t,.95,method='higher')
        tstat=abs(result[name])/np.array(errors)
        result['adj_p']=(B+1-np.searchsorted(np.sort(max_t),tstat))/(B+1)
        result['lo']=result[name]-threshold*np.array(errors)
        result['hi']=result[name]+threshold*np.array(errors)
    return result

if __name__=='__main__':
    dates,px,_=universe()
    values={}
    for name in ['discovery','validation','holdout']:values.update(local(dates,px,name))
    rows=[]
    for c,(i,j,h,side) in enumerate(KEYS):
        row={k:v[c].item() for k,v in values.items()}
        consistent=row['discovery']*row['validation']>0 and row['validation']*row['holdout']>0
        rows.append(dict(sector=BOTH[i],stock=BOTH[j],lag=h,direction=side,**row,stable=consistent and row['adj_p']<=.05))
    write('pairwise_sensitivity.csv',rows)
    summary={}
    for side in ['sector_first','stock_first','difference']:
        group=[r for r in rows if r['direction']==side]
        summary[side]={'min_n':min(r['holdout_n'] for r in group),'max_n':max(r['holdout_n'] for r in group),
            'stable':sum(r['stable'] for r in group),'hits':sum(r['adj_p']<=.05 for r in group),
            'min_p':min(group,key=lambda r:r['adj_p'])}
    save('pairwise_sensitivity.json',summary)
    print(summary)
