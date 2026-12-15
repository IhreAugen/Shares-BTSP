"""Secondary diagnostics, chosen after inspecting the main models. No tuning or replacement."""
from common import (P, np, read, write, save, daily, block_means, mean_intervals,
                    SECTORS, STOCKS, MARKET, OOS)
from forecast import FUND, walk, fit, rank_measures


def trend(p,y):
    valid=y!=0
    return dict(n=len(y),up=int((y>0).sum()),flat=int((~valid).sum()),
                corr=float(np.corrcoef(p,y)[0,1]),
                sign_accuracy=float((p[valid]*y[valid]>0).mean()),
                always_down=float((y[valid]<0).mean()),
                rmse_pp=float(np.sqrt(np.mean((p-y)**2))),
                r2_zero=float(1-np.sum((p-y)**2)/(y@y)))


def fund_extra(dates,px):
    start=np.flatnonzero(np.isfinite(px['024574']))[0]
    dates=dates[start:]
    base=np.column_stack([px[k][start:] for k in FUND])
    market=np.column_stack([px[k][start:] for k in ['024574','159221',MARKET]])
    out={}
    for h in (1,5):
        _,target,est,meta=walk(dates,base,h,True)
        _,_,simple,meta0=walk(dates,market,h,True)
        assert list(meta)==list(meta0)
        idx=np.flatnonzero(np.isfinite(target[:,0]+est['all'][:,0]))
        pred=est['all'][idx,0]
        y=target[idx,0]
        mkt=simple['all'][idx,0]
        half=len(y)//2
        delay=trend(pred[:-1],target[idx[:-1]+1,0])
        correct=(pred*y>0).astype(float)
        down=(y<0).astype(float)
        values=np.column_stack((y,pred,y*y,pred*pred,y*pred,correct-down,y!=0,
                     (y-est['own'][idx,0])**2-(y-pred)**2,(y-mkt)**2-(y-pred)**2,
                     (pred>0)*y,pred>0,(pred<0)*y,pred<0))
        def derived(v):
            a,b,aa,bb,ab,gain,n,ms,market_ms,pos,np1,neg,np2=v.T
            corr=(ab-a*b)/np.sqrt((aa-a*a)*(bb-b*b))
            return np.column_stack((corr,gain/n,ms,market_ms,pos/np1-neg/np2))
        def intervals(length):
            draws=block_means(values,length)
            draws=draws[(draws[:,10]>0)&(draws[:,12]>0)]
            names=['corr','accuracy_gain_vs_down','mse_gain_vs_own','mse_gain_vs_market','positive_minus_negative_pp']
            stats=np.column_stack((derived(values.mean(0)[None,:]).ravel(),
                                   np.quantile(derived(draws),[.025,.975],axis=0).T))
            return {k:v.tolist() for k,v in zip(names,stats)}
        # Approximate outcome dispersion, using only historical walk-forward residuals.
        residuals=y-pred
        latest=est['all'][-1,0]
        out[str(h)]=dict(main=trend(pred,y),market_control=trend(mkt,y),
                        first_half=trend(pred[:half],y[:half]),second_half=trend(pred[half:],y[half:]),
                        delayed_same_scores=delay,nonoverlap=[trend(pred[i::h],y[i::h]) for i in range(h)],
                        positive_count=int((pred>0).sum()),positive_mean_pp=float(y[pred>0].mean()),
                        negative_count=int((pred<0).sum()),negative_mean_pp=float(y[pred<0].mean()),
                        shifted_error_quantiles_pp=(latest+np.quantile(residuals,[.1,.9])).tolist(),
                        block={str(l):intervals(l) for l in (5,10,20)})
    return out


def peers(dates,px,codes,label):
    levels=np.column_stack([px[k] for k in codes])
    ret=daily(levels)
    first=int(np.searchsorted(dates,OOS))
    rows=[]
    out={}
    for h in (1,5):
        f,y,est,meta=walk(dates,levels,h,False)
        neighbor=np.full_like(y,np.nan)
        gap=np.full_like(y,np.nan)
        last=None
        choices=[]
        for t,(origin,index) in meta.items():
            if origin!=last:
                # Learn peers only from the same historical dates used by the base forecast.
                cov=np.cov(ret[index].T,ddof=0)
                corr=cov/np.sqrt(np.outer(cov.diagonal(),cov.diagonal()))
                other=np.argmax(corr-2*np.eye(len(codes)),axis=1)
                means=ret[index].mean(0)
                slope=cov[np.arange(len(codes)),other]/cov[other,other]
                noise=np.sqrt(cov.diagonal()-slope**2*cov[other,other])
                fits=[]
                for j,k in enumerate(other):
                    cols=np.r_[5*j:5*j+5,5*k:5*k+5]
                    a,b=fit(f[index][:,cols],y[index,j:j+1])
                    fits.append((cols,a[0],b[:,0]))
                last=origin
            block=ret[t-4:t+1]-means
            gap[t]=-np.sum(block-block[:,other]*slope,axis=0)/(np.sqrt(5)*noise)
            for j,(cols,a,b) in enumerate(fits):neighbor[t,j]=a+f[t,cols]@b
            choices.append(other.tolist())
            rows.append(dict(h=h,date=dates[t],last_label=dates[index[-1]+h],
                **{'peer_'+s:codes[other[j]] for j,s in enumerate(codes)},
                **{'model_'+s:neighbor[t,j] for j,s in enumerate(codes)},
                **{'reversal_'+s:gap[t,j] for j,s in enumerate(codes)}))
        valid=np.isfinite(y+neighbor).all(1)
        ic0=rank_measures(est['own'][valid],y[valid])[0]
        ic,spread,_=rank_measures(neighbor[valid],y[valid])
        reversal,gap_spread,_=rank_measures(gap[valid],y[valid])
        mat=np.full((len(dates),5),np.nan)
        mat[valid]=np.column_stack((ic,ic-ic0,100*spread,reversal,100*gap_spread))
        metrics=mean_intervals(mat[first:],20)
        keys=['peer_ic','peer_gain_vs_own','peer_spread_bp','gap_reversal_ic','gap_spread_bp']
        out[str(h)]={k:r.tolist() for k,r in zip(keys,metrics)}
        if label=='stocks':
            matches=np.array(choices)==(np.arange(len(codes))^1)
            out[str(h)]['own_industry_fraction']=float(matches.mean())
    write(label+'_peer_scores.csv',rows)
    return out


if __name__=='__main__':
    dates,px=read()
    results=dict(fund=fund_extra(dates,px),stocks=peers(dates,px,STOCKS,'stocks'),
                 sectors=peers(dates,px,SECTORS,'sectors'))
    save('diagnostics.json',results)
    for h in ('1','5'):
        print(h,results['fund'][h]['block']['20'])
        print('stocks',results['stocks'][h])
