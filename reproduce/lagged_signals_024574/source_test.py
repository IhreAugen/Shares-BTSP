"""Exploratory source attribution, after observing the main comparisons."""
from common import P, np, read, save, write, block_means
from forecast import FUND, walk, fit
from check import fit_augmented


def noise_features(logret,train):
    """Project daily fund log returns on ETF returns using the training dates only."""
    a,b=np.linalg.lstsq(np.column_stack((np.ones(len(train)),logret[train,1])),
                        logret[train,0],rcond=None)[0]
    e=logret[:,0]-a-b*logret[:,1]
    assert abs(e[train].mean())<1e-12 and abs(e[train]@logret[train,1])<1e-10
    f=np.full((len(e),4),np.nan)
    for k,h in enumerate((1,5,20)):
        w=np.lib.stride_tricks.sliding_window_view(e,h)
        f[h-1:,k]=w.sum(1)
    f[19:,3]=np.sqrt((w*w).mean(1))
    return f,a,b


def compare(y,before,after):
    def terms(p):
        return [p,p*p,p*y,(p-y)**2,(p*y>0).astype(float)]
    data=np.column_stack([y,y*y,y!=0,*terms(before),*terms(after)])
    def effect(v):
        m,q,valid,u,uu,uy,se,hit,v1,vv,vy,se1,hit1=v.T
        def corr(x,xx,xy):return (xy-m*x)/np.sqrt((xx-x*x)*(q-m*m))
        return np.column_stack([corr(v1,vv,vy)-corr(u,uu,uy),se-se1,(hit1-hit)/valid])
    obs=effect(data.mean(0)[None,:])[0]
    result={}
    for length in [5,20]:
        draws=effect(block_means(data,length))
        ci=np.quantile(draws,[.025,.975],axis=0)
        result[str(length)]=dict(zip(['change_corr','reduction_mse_pp2','change_accuracy'],
                                      np.vstack((obs,ci)).T.tolist()))
    return result


def run():
    dates,prices=read()
    start=np.flatnonzero(np.isfinite(prices['024574']))[0]
    level=np.column_stack([prices[k][start:] for k in FUND])
    dates=dates[start:]
    logr=np.vstack((np.full(2,np.nan),100*np.diff(np.log(level[:,:2]),axis=0)))
    rows=[]
    out={}
    for h in [1,5]:
        f,target,est,meta=walk(dates,level,h,True)
        pred={key:np.full(len(f),np.nan) for key in ['sectors','etf_sectors','all','all_noise']}
        last=None
        err=0.
        for t,(origin,train) in meta.items():
            if last!=origin:
                x,a,b=noise_features(logr,train)
                all_x=np.column_stack([f,x])
                groups=[f[:,10:],f[:,5:],f,all_x]
                coefs=[fit(z[train],target[train]) for z in groups]
                assert train[-1]+h<=origin
                last=origin
            for key,z,(intercept,coef) in zip(pred,groups,coefs):
                pred[key][t]=(intercept+z[t]@coef)[0]
                if t==origin or t==len(f)-1:
                    alt=fit_augmented(z[train],target[train],z[t])[0]
                    err=max(err,abs(float(alt-pred[key][t])))
            row=dict(h=h,date=dates[t],fit=dates[origin],last_label=dates[train[-1]+h],
                    slope=b,intercept_pp=a,tracking_log_gap_5d_pp=x[t,1],
                    end=dates[t+h] if t+h<len(f) else '',
                    realized_pp=target[t,0] if t+h<len(f) else '')
            rows.append(dict(**row,**{k:v[t] for k,v in pred.items()}))
        assert err<1e-9
        assert np.allclose(pred['all'],est['all'][:,0],equal_nan=True,atol=1e-11,rtol=0)
        ix=np.flatnonzero(np.isfinite(target[:,0]+pred['all']))
        y=target[ix,0]
        def measures(p):
            return dict(corr=float(np.corrcoef(y,p[ix])[0,1]),
                        rmse_pp=float(np.sqrt(np.mean((y-p[ix])**2))),
                        accuracy=float((y*p[ix]>0).sum()/(y!=0).sum()),
                        latest_prediction_pp=float(p[-1]))
        gain={}
        for before,after in [('sectors','all'),('etf_sectors','all'),('all','all_noise')]:
            gain[before+'_to_'+after]=compare(y,pred[before][ix],pred[after][ix])
        out[str(h)]=dict(n=len(y),models={k:measures(p) for k,p in pred.items()},
                         gains=gain,independent_fit_max_diff=err)
        print(h,out[str(h)]['models'],[v['20'] for v in gain.values()])
    write('fund_source_forecasts.csv',rows)
    save('fund_source.json',out)


if __name__=='__main__':run()
