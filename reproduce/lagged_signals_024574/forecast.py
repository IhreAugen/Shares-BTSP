"""Temporal moment projections. Every training label ends at or before its fit date."""
from common import np, P, B, SEED, OOS, STOCKS, SECTORS, daily, read, write, save, block_means, mean_intervals
from scipy.stats import rankdata

SIGNALS=['r1','r5','r20','rms20','downside']
FUND=['024574','159221',*SECTORS]


def inputs(level):
    """Five features per instrument. Require a full 20-return history for each row."""
    r=daily(level)
    f=np.full((*level.shape,5),np.nan)
    for j,h in enumerate((1,5,20)):
        f[h:,:,j]=100*(level[h:]/level[:-h]-1)
    windows=np.lib.stride_tricks.sliding_window_view(r,20,axis=0)
    f[19:,:,3]=np.sqrt(np.mean(windows**2,axis=2))
    f[:,:,4]=np.maximum(-r-1,0)
    return f.reshape(len(f),-1)


def ahead(level,h):
    r=np.full_like(level,np.nan)
    finite=np.isfinite(level).all(1)
    valid=np.lib.stride_tricks.sliding_window_view(finite,h+1).all(1)
    r[:-h]=100*(level[h:]/level[:-h]-1)
    r[np.flatnonzero(~valid)]=np.nan
    return r


def fit(x,y):
    """Return the ridge projection in original units; use one identity per standardized Gram."""
    mx,my=x.mean(0),y.mean(0)
    sd=x.std(axis=0)
    sd[sd<1e-12]=1
    z=(x-mx)/sd
    cov=z.T@z/len(x)
    cross=z.T@(y-my)/len(x)
    beta=np.linalg.solve(cov+np.eye(x.shape[1]),cross)/sd[:,None]
    return my-mx@beta,beta


def walk(dates,level,h,is_fund):
    f=inputs(level)
    target=ahead(level[:,:1] if is_fund else level,h)
    available=np.isfinite(f).all(1)
    complete=np.flatnonzero(available&np.isfinite(target).all(1))
    window=126 if is_fund else 252
    first=complete[window-1]+h
    if not is_fund:first=max(first,int(np.searchsorted(dates,OOS)))
    methods=['own','all','mean','momentum']+(['with_etf'] if is_fund else [])
    estimates={k:np.full_like(target,np.nan) for k in methods}
    fit_info={}
    for origin in range(first,len(dates),5):
        stop=np.searchsorted(complete,origin-h,side='right')
        train=complete[stop-window:stop]
        assert len(train)==window and train[-1]+h<=origin
        test=np.arange(origin,min(len(dates),origin+5))
        test=test[available[test]]
        if not len(test):continue
        x,y=f[train],target[train]
        a,b=fit(x,y)
        estimates['all'][test]=a+f[test]@b
        estimates['mean'][test]=y.mean(0)
        estimates['momentum'][test]=f[test,1::5][:,:y.shape[1]]
        for j in range(y.shape[1]):
            sl=slice(5*j,5*j+5)
            a1,b1=fit(x[:,sl],y[:,j:j+1])
            estimates['own'][test,j]=(a1+f[test,sl]@b1).ravel()
        if is_fund:
            a2,b2=fit(x[:,:10],y)
            estimates['with_etf'][test]=a2+f[test,:10]@b2
        for t in test:fit_info[int(t)]=(int(origin),train)
    return f,target,estimates,fit_info


def latest_uncertainty(train_x,train_y,signal):
    """Resample dated signal/label pairs, recomputing scale, covariances and projection."""
    n,p=train_x.shape
    block=5
    rng=np.random.default_rng(SEED)
    starts=rng.integers(n,size=(B,(n+block-1)//block))
    idx=((starts[:,:,None]+np.arange(block))%n).reshape(B,-1)[:,:n]
    preds=[]
    for i in range(0,B,32):
        x=train_x[idx[i:i+32]]
        y=train_y[idx[i:i+32]]
        mx,my=x.mean(1),y.mean(1)
        sd=x.std(1)
        sd[sd<1e-12]=1
        z=(x-mx[:,None,:])/sd[:,None,:]
        cov=(z.swapaxes(1,2)@z)/n
        cross=(z.swapaxes(1,2)@(y-my[:,None,:]))/n
        b=np.linalg.solve(cov+np.eye(p),cross)
        preds.extend((my[:,0]+np.sum((signal-mx)/sd*b[:,:,0],axis=1)).tolist())
    return dict(resample_prediction_quantiles_pp=np.quantile(preds,[.025,.5,.975]).tolist(),
                fraction_positive_coeff_predictions=float(np.mean(np.array(preds)>0)))


def fund_scores(y,p,base,own):
    valid=y!=0
    p_err=(p-y)**2
    ref=(base-y)**2
    own_err=(own-y)**2
    stats=np.column_stack((y,p,y*y,p*p,y*p,p_err,ref,own_err,
                           (y*p>0).astype(float),valid.astype(float)))
    v=block_means(stats,5)
    y0,p0,y2,p2,yp,se,ref_se,own_se,correct,den=v.T
    correlations=(yp-y0*p0)/np.sqrt((y2-y0*y0)*(p2-p0*p0))
    def ci(x):return np.quantile(x,[.025,.975]).tolist()
    return dict(correlation=float(np.corrcoef(y,p)[0,1]),correlation_ci=ci(correlations),
        correct=int((y*p>0).sum()),nonzero=int(valid.sum()),accuracy=float(np.mean((y*p)[valid]>0)),
        accuracy_ci=ci(correct/den),rmse_pp=float(np.sqrt(p_err.mean())),
        r2_vs_mean=float(1-p_err.sum()/ref.sum()),r2_vs_mean_ci=ci(1-se/ref_se),
        r2_vs_zero=float(1-p_err.sum()/(y@y)),mse_gain_vs_own=float(own_err.mean()-p_err.mean()),
        mse_gain_vs_own_ci=ci(own_se-se))


def fund_study(dates,prices):
    level=np.column_stack([prices[k] for k in FUND])
    start=np.flatnonzero(np.isfinite(level[:,0]))[0]
    level,dates=level[start:],dates[start:]
    records=[]
    result={}
    for h in (1,5):
        f,target,est,meta=walk(dates,level,h,True)
        valid=np.flatnonzero(np.isfinite(est['all'][:,0]+target[:,0]))
        y=target[valid,0]
        summary=dict(first=dates[valid[0]],last_label=dates[valid[-1]+h],n=len(y),
                    up=int((y>0).sum()),flat=int((y==0).sum()),
                    always_up=float(np.mean(y[y!=0]>0)),zero_rmse_pp=float(np.sqrt(np.mean(y*y))))
        for method in ('own','with_etf','all','mean'):
            summary[method]=fund_scores(y,est[method][valid,0],est['mean'][valid,0],est['own'][valid,0])
        t=len(f)-1
        fit_date,train=meta[t]
        a,b=fit(f[train],target[train])
        contributions=((f[t]-f[train].mean(0))*b[:,0]).reshape(-1,5).sum(1)
        assert abs(target[train].mean()+contributions.sum()-est['all'][t,0])<1e-10
        latest=dict(as_of=dates[t],fit_day=dates[fit_date],last_label=dates[train[-1]+h],
                    forecast_pp={k:float(est[k][t,0]) for k in ('all','own','with_etf','mean')},
                    input_contributions_pp=dict(zip(FUND,contributions.tolist())),
                    **latest_uncertainty(f[train],target[train],f[t]))
        summary['latest']=latest
        for t in meta:
            fit_date,training=meta[t]
            records.append(dict(h=h,signal_date=dates[t],fit_date=dates[fit_date],train_start=dates[training[0]],
                     last_label=dates[training[-1]+h],target_end=dates[t+h] if t+h<len(dates) else '',
                     realized_pp=target[t,0] if t+h<len(dates) else '',
                     **{k:est[k][t,0] for k in ('own','with_etf','all','mean','momentum')}))
        result[str(h)]=summary
    write('fund_forecasts.csv',records)
    save('fund_results.json',result)
    for h,r in result.items():print('fund',h,r['n'],r['all']['correlation'],r['all']['accuracy'],r['all']['r2_vs_mean'],r['latest']['forecast_pp'])


def rank_measures(scores,actual):
    """One rank correlation and one top-two minus bottom-two spread per date."""
    a=rankdata(scores,axis=1)
    b=rankdata(actual,axis=1)
    a-=a.mean(1,keepdims=True)
    b-=b.mean(1,keepdims=True)
    ic=(a*b).sum(1)/np.sqrt((a*a).sum(1)*(b*b).sum(1))
    ranked=np.take_along_axis(actual,np.argsort(scores,axis=1,kind='stable'),axis=1)
    spread=ranked[:,-2:].mean(1)-ranked[:,:2].mean(1)
    excess=ranked[:,-2:].mean(1)-actual.mean(1)
    return ic,spread,excess


def score_panel(dates,est,actual,start):
    eligible=np.isfinite(est['all']).all(1)&np.isfinite(actual).all(1)
    indices=np.flatnonzero(eligible)
    metrics={}
    for method in ('own','all','momentum','mean'):
        ic,spread,excess=rank_measures(est[method][eligible],actual[eligible])
        metrics[method+'_ic']=ic
        metrics[method+'_spread_bp']=spread*100
        metrics[method+'_top_excess_bp']=excess*100
    for key in ('ic','spread_bp','top_excess_bp'):
        metrics['gain_'+key]=metrics['all_'+key]-metrics['own_'+key]
    values=np.full((len(dates)-start,len(metrics)),np.nan)
    values[indices-start]=np.column_stack(list(metrics.values()))
    intervals=mean_intervals(values,20)
    summary=dict(n=len(indices),first=dates[indices[0]],last=dates[indices[-1]],
                 estimates={k:v.tolist() for k,v in zip(metrics,intervals)})
    summary['subperiods']={}
    for label,mask in [('2021_2023',dates[indices]<'20240101'),('2024_2026',dates[indices]>='20240101')]:
        summary['subperiods'][label]=dict(n=int(mask.sum()),all_ic=float(metrics['all_ic'][mask].mean()),
            gain_ic=float(metrics['gain_ic'][mask].mean()),spread_bp=float(metrics['all_spread_bp'][mask].mean()))
    return summary,indices,metrics,values[:,[list(metrics).index(k) for k in ('all_ic','gain_ic')]]


def selection_study(dates,prices):
    results={}
    all_tests=[]
    names=[]
    start=int(np.searchsorted(dates,OOS))
    for label,codes in [('sectors',SECTORS),('stocks',STOCKS)]:
        levels=np.column_stack([prices[k] for k in codes])
        out={}
        scores=[]
        for h in (1,5):
            f,target,est,meta=walk(dates,levels,h,False)
            delay=np.full_like(target,np.nan)
            delay[:-1]=target[1:]
            tests={'close':target,'delayed':delay}
            if label=='stocks' and h==1:
                intraday=np.full_like(target,np.nan)
                intraday[:-1]=np.column_stack([prices['intraday_'+k][1:] for k in codes])
                tests['open_to_close']=intraday
            for timing,actual in tests.items():
                key=f'{h}_{timing}'
                summary,indices,metrics,values=score_panel(dates,est,actual,start)
                out[key]=summary
                if timing=='close':
                    all_tests.append(values)
                    names.extend([f'{label}_{h}_all_ic',f'{label}_{h}_gain_ic'])
                print(label,key,summary['n'],'IC/own/diff/spread',
                      [round(summary['estimates'][k][0],5) for k in ('all_ic','own_ic','gain_ic','all_spread_bp')])
            for t,(origin,train) in meta.items():
                def present(row):return [v if np.isfinite(v) else '' for v in row]
                row=dict(h=h,signal=dates[t],fit=dates[origin],first_train=dates[train[0]],last_label=dates[train[-1]+h],
                         end=dates[t+h] if t+h<len(dates) else '')
                for k,values in [('all',est['all'][t]),('own',est['own'][t]),('ret',target[t])]:
                    row.update({k+'_'+code:v for code,v in zip(codes,present(values))})
                scores.append(row)
        write(label+'_forecasts.csv',scores)
        results[label]=out
    # Simultaneous family: two universes x two horizons x IC and incremental IC.
    mat=np.column_stack(all_tests)
    observed=np.nanmean(mat,axis=0)
    draws=block_means(np.column_stack((np.nan_to_num(mat),np.isfinite(mat))),20)
    boot=draws[:,:len(names)]/draws[:,len(names):]
    sd=boot.std(0,ddof=1)
    maxima=(np.abs(boot-observed)/sd).max(1)
    q=float(np.quantile(maxima,.95,method='higher'))
    results['simultaneous']={k:[float(v),float(v-q*s),float(v+q*s)] for k,v,s in zip(names,observed,sd)}
    save('selection.json',results)


if __name__=='__main__':
    dates,prices=read()
    fund_study(dates,prices)
    selection_study(dates,prices)
