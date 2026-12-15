"""Forecast from a time-stacked PSD moment matrix. All units are percentage points."""
import csv
from common import P, np, daily, write, save, OOS
from dataset import GROUPS, FUND, EQUITIES, SECTORS, LAGS, HORIZONS, universe, matrix
from forecast import inputs, ahead

def past(x,d):
    if not d:return x
    z=np.full_like(x,np.nan)
    z[d:]=x[:-d]
    return z

def lagged(x):
    r=daily(x)
    return np.stack([past(r,h-1) for h in LAGS],axis=-1)

def public(x):
    """Six closing-price features in Microsoft Qlib Alpha158DL. Standard deviations use ddof=1."""
    features=[]
    for n in (5,20):
        window=np.lib.stride_tricks.sliding_window_view(x,n,axis=0)
        ma=np.full_like(x,np.nan)
        sd=ma.copy()
        ma[n-1:]=window.mean(-1)
        sd[n-1:]=window.std(-1,ddof=1)
        features.extend((past(x,n)/x,ma/x,sd/x))
    return np.stack(features,axis=-1)

def signals(x):
    l=lagged(x)
    q=public(x)
    prior=inputs(x).reshape(len(x),x.shape[1],5)
    return dict(lag=l,qlib=q,now=l[:,:,:1],prior=prior,both=np.concatenate((l,q),axis=-1))

def standardize(x,train,test):
    u=x[train]
    mean=u.mean(0)
    sd=u.std(0)
    sd[sd<1e-12]=1.
    return (u-mean)/sd,(x[test]-mean)/sd

def joint_gram(x,y):
    """Empirical moment of centered variables with the ridge term on signals only."""
    both=np.column_stack((x,y-y.mean(0)))
    return both.T@both/len(both)

def single(x,y,train,test,audit=None):
    u,v=standardize(x,train,test)
    labels=y[train]
    gram=joint_gram(u,labels)
    m=u.shape[1]
    if audit is not None:
        ev=np.linalg.eigvalsh(gram)
        assert ev[0]>-1e-9
        audit.append([len(gram),float(ev[0]),float(ev[-1])])
    coef=np.linalg.solve(gram[:m,:m]+np.eye(m),gram[:m,m:])
    return labels.mean(0)+v@coef

def stock_projection(u,v,y,own_only=False):
    """One regression per stock. Eliminate the shared sector block by Schur complement."""
    n=len(u)
    count=y.shape[1]
    width=u.shape[-1]
    own=u[:,:count,:].transpose(1,0,2)
    centered=y-y.mean(0)
    # Each own-history Gram is k by k. All stocks share exactly the same training dates.
    lhs=own.swapaxes(1,2)@own/n+np.eye(width)
    rhs=(own.swapaxes(1,2)@centered.T[:,:,None])/n
    test_own=v[:,:count,:].transpose(1,0,2)
    if own_only:
        beta=np.linalg.solve(lhs,rhs)
        return y.mean(0)+(test_own@beta)[:,:,0].T
    sector=u[:,count:,:].reshape(n,-1)
    test_sector=v[:,count:,:].reshape(len(v),-1)
    # A = S'S/n+I, F_j = S'X_j/n, B_j = S'Y_j/n.
    z=np.column_stack((sector,u[:,:count,:].reshape(n,-1),centered))
    cross=sector.T@z/n
    m=sector.shape[1]
    cross[:,:m]+=np.eye(m)
    partial=np.linalg.solve(cross[:,:m],cross[:,m:])
    f=cross[:,m:-count].reshape(m,count,width).transpose(1,0,2)
    af=partial[:,:-count].reshape(m,count,width).transpose(1,0,2)
    ab=partial[:,-count:].T[:,:,None]
    b=np.linalg.solve(lhs-f.swapaxes(1,2)@af,rhs-f.swapaxes(1,2)@ab)
    c=ab-af@b
    return y.mean(0)+(test_own@b+test_sector@c)[:,:,0].T

def windows(dates,x,target,h,isfund):
    full=np.isfinite(x).all(1)
    present=np.zeros(len(x),bool)
    present[20:]=np.lib.stride_tricks.sliding_window_view(full,21).all(1)
    complete=np.flatnonzero(present&np.isfinite(target).all(1))
    n=126 if isfund else 252
    first=complete[n-1]+h
    if not isfund:first=max(first,int(np.searchsorted(dates,OOS)))
    for t in range(first,len(x),5):
        train=complete[complete<=t-h][-n:]
        assert len(train)==n and train[-1]+h<=t
        test=np.arange(t,min(len(x),t+5))
        test=test[present[test]]
        if test.size:yield t,train,test

def run_fund(d,p):
    x=matrix(p,FUND+GROUPS['B'])
    base=x[:,:len(FUND)]
    features={k:v.reshape(len(d),-1) for k,v in signals(base).items()}
    features['lag_stocks']=lagged(x).reshape(len(d),-1)
    features['own']=features['lag'][:,:len(LAGS)]
    features['sector_only']=features['lag'][:,2*len(LAGS):]
    with (P/'previous_fund.csv').open() as fp:
        old={(int(r['h']),r['signal_date']):r for r in csv.DictReader(fp)}
    rows=[]
    checks=[]
    old_error=[]
    for h in HORIZONS:
        y=ahead(x[:,:1],h)
        for origin,train,test in windows(d,x,y,h,True):
            pred={k:single(a,y,train,test,checks if k=='lag' else None)[:,0] for k,a in features.items()}
            pred['mean']=np.repeat(y[train].mean(),len(test))
            for j,t in enumerate(test):
                row=dict(h=h,day=d[t],fit=d[origin],start=d[train[0]],last=d[train[-1]+h],
                    end=d[t+h] if t+h<len(d) else '',actual=y[t,0] if t+h<len(d) else '',
                    delayed=y[t+1,0] if t+1+h<len(d) else '',**{k:v[j] for k,v in pred.items()})
                if h in [1,5]:
                    prev=old[h,d[t]]
                    assert row['last']==prev['last_label'] and row['end']==prev['target_end']
                    old_error.append(abs(float(prev['all'])-row['prior']))
                rows.append(row)
    assert len(old_error)==len(old) and max(old_error)<1e-10
    write('fund_daily.csv',rows)
    info=dict(compared_prior=len(old_error),prior_max_abs_pp=float(max(old_error)),
              gram_size=checks[0][0],min_eigenvalue=min(a[1] for a in checks),fits=len(checks))
    save('fund_fits.json',info)
    print(info,flush=True)

def run_stocks(d,p):
    price=matrix(p,EQUITIES)
    x=matrix(p,EQUITIES+SECTORS)
    features=signals(x)
    public_sorts=dict(roc5=past(price,5)/price,rev20=1-price/past(price,20),
           mom12_1=past(price,20)/past(price,250)-1,
           alpha101=matrix(p,['alpha_'+c for c in EQUITIES]))
    metadata=[]
    for h in HORIZONS:
        y=ahead(price,h)
        out={k:np.full_like(y,np.nan) for k in [*features,'own']}
        out.update(public_sorts)
        out['actual']=y
        out['delayed']=np.vstack((y[1:],np.full((1,y.shape[1]),np.nan)))
        out['next_intra']=np.vstack((matrix(p,['intra_'+c for c in EQUITIES])[1:],np.full((1,y.shape[1]),np.nan)))
        out['fit']=np.full(len(d),-1,int)
        for origin,train,test in windows(d,x,y,h,False):
            for k,a in features.items():
                u,v=standardize(a,train,test)
                out[k][test]=stock_projection(u,v,y[train])
                if k=='lag':
                    out['own'][test]=stock_projection(u,v,y[train],True)
            out['fit'][test]=origin
            metadata.append(dict(h=h,fit=d[origin],start=d[train[0]],last=d[train[-1]+h],
                first=d[test[0]],through=d[test[-1]],count=len(test)))
        np.savez_compressed(P/f'stocks_{h}.npz',dates=d,codes=np.array(EQUITIES),**out)
        print('stock horizon',h,int((out['fit']>=0).sum()),flush=True)
    write('stock_windows.csv',metadata)

if __name__=='__main__':
    d,p,_=universe()
    run_fund(d,p)
    run_stocks(d,p)
