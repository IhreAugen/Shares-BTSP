"""Nested mixed-moment forecasts on a frozen clock. No full-sample standardization."""
from common import P, np, daily, save, write
from assemble import read_panel, matrix, EQUITIES, D, MARKET, SECTORS, FUND, CFG, OLD
from forecast import ahead, inputs
from projections import lagged, public, past
from scipy.linalg import cholesky, solve_triangular
import json, time, sys, csv

HS=[5,1,10,20]
SCALES=CFG['scales']
SOURCES={'fund':['024574'],'stock':EQUITIES,'external':D}
LEVELS=['rv','linear','mix3','mix4','no_flow']
BENCH=['lag','prior','qlib','buckets']
SORTS=['roc5','rev20','mom12_1','alpha101']
EXTRA=['prior_enriched']

def rolling(x,w,minimum=None):
    """Trailing arithmetic mean, with required number of finite days, no imputation."""
    a=np.full_like(x,np.nan)
    z=np.lib.stride_tricks.sliding_window_view(x,w,axis=0)
    ok=np.isfinite(z)
    n=ok.sum(-1)
    a[w-1:]=np.where(n>=(w if minimum is None else minimum),
                     np.where(ok,z,0.).sum(-1)/np.maximum(n,1),np.nan)
    return a

def features(d,p,name,variant):
    fund=name=='fund'
    codes=SOURCES[name]
    n=len(codes)
    universe=codes+(['159221'] if fund else [])+SECTORS
    hist=matrix(p,universe)
    level=matrix(p,universe+[MARKET])
    r=daily(level)
    strength=[]
    risk=[]
    for h in SCALES:
        perf=100*(level/past(level,h)-1)
        perf[:,-11:-1]-=perf[:,-1:]
        strength.append(perf)
        risk.append(np.sqrt(rolling(r*r,h)))
    flow=matrix(p,['f_'+k for k in (['159221'] if fund else codes)])
    lag=0 if variant=='same_day' else 1
    flow=past(flow,lag)
    means=[]
    for h in SCALES:
        minimum=int(np.ceil(.8*h)) if variant=='partial' else h
        means.append(rolling(flow,h,minimum))
    amt=np.stack(means,axis=-1)
    s=np.stack(strength,axis=-1)
    v=np.stack(risk,axis=-1)
    # Inputs in the previous study, without the additional market column.
    base={'prior':inputs(hist).reshape(len(hist),len(universe),-1),
          'qlib':public(hist),'lag':lagged(hist)}
    blocks=[]
    for lo,hi in zip([0]+CFG['lead_lags'][:-1],CFG['lead_lags']):
        blocks.append(past(rolling(r[:,:-1],hi-lo),lo))
    base['buckets']=np.stack(blocks,axis=-1)
    price=hist[:,:n]
    if fund:sorts={}
    else:sorts=dict(roc5=past(price,5)/price,rev20=1-price/past(price,20),
                   mom12_1=past(price,20)/past(price,250)-1,
                   alpha101=matrix(p,['alpha_'+k for k in codes]))
    full=np.isfinite(hist).all(1)
    valid=np.r_[np.zeros(20,bool),np.lib.stride_tricks.sliding_window_view(full,21).all(1)]
    if variant!='reference':valid&=np.isfinite(amt).all((1,2))
    for key in base:assert np.isfinite(base[key][valid]).all(),key
    return dict(price=price,s=s,v=v,flow=amt,base=base,valid=valid,sorts=sorts,n=n,lag=lag)

def standard(a,n):
    mu=a[:n].mean(0)
    sd=a[:n].std(0)
    return (a-mu)/np.where(sd<1e-12,1.,sd)

def gram_predict(x,y,n,ends):
    """Cholesky principal prefixes give each fixed nested ridge regression exactly."""
    train=x[:n]
    means=y.mean()
    gram=train.T@train/n
    cross=train.T@(y-means)/n
    gram.flat[::len(gram)+1]+=1.
    low=cholesky(gram,lower=True,check_finite=False,overwrite_a=True)
    rhs=np.column_stack((cross,x[n:].T))
    whitened=solve_triangular(low,rhs,lower=True,check_finite=False)
    delta=np.cumsum(whitened[:,:1]*whitened[:,1:],axis=0)
    return {k:means+delta[end-1] for k,end in ends.items()}

def select(a,j,count):
    # Target instrument plus every exogenous instrument. Never include peers by accident.
    return np.concatenate((a[:,j:j+1],a[:,count:]),axis=1)

def build_blocks(s,v,f,n):
    """Products at equal horizons, after centering the primitives inside the training fold."""
    def flat(a):return a.reshape(len(a),-1)
    return [flat(s),flat(v),f,standard(flat(s*v),n),standard(flat(s*f[:,None]),n),
            standard(flat(v*f[:,None]),n),standard(flat(s*v*f[:,None]),n)]

def decide_windows(d,feat,h,name):
    y=ahead(feat['price'],h)
    valid=feat['valid']
    n=126 if name=='fund' else 252
    eligible=np.flatnonzero(valid&np.isfinite(y).all(1))
    first=int(eligible[n-1]+h)
    if name!='fund':first=max(first,int(np.searchsorted(d,'20210101')))
    for origin in range(first,len(d),5):
        train=eligible[eligible<=origin-h][-n:]
        test=np.arange(origin,min(origin+5,len(d)))
        test=test[valid[test]]
        if not len(test):continue
        assert len(train)==n and train[-1]+h<=origin
        yield origin,train,test,y[train]

def simultaneous_benchmarks(a,y,n):
    """The previous regression uses an exact shared-sector Schur complement."""
    from projections import stock_projection
    return stock_projection(a[:n],a[n:],y)

def predict(d,p,name,variant,h,feat,keep_diagnostics=False):
    ref=variant=='reference'
    ncol=feat['n']
    price=feat['price']
    target=ahead(price,h)
    method_names=BENCH+([] if ref else LEVELS+EXTRA)
    out={k:np.full_like(target,np.nan) for k in method_names}
    maps={k:np.full(len(d),-1,int) for k in ['fit','first','last']}
    details=[]
    clocks=[]
    nfit=0
    last_gram=None
    for origin,train,test,y in decide_windows(d,feat,h,name):
        idx=np.r_[train,test]
        n=len(train)
        maps['fit'][test]=origin
        maps['first'][test]=train[0]
        maps['last'][test]=train[-1]+h
        clocks.append(dict(h=h,fit=d[origin],train_start=d[train[0]],train_last_signal=d[train[-1]],
                  label_end=d[train[-1]+h],signals='|'.join(d[test]),train_rows=n,
                  train_indices=' '.join(map(str,train))))
        base={k:standard(feat['base'][k][idx],n) for k in BENCH}
        for k in BENCH:out[k][test]=simultaneous_benchmarks(base[k],y,n)
        if ref:continue
        z=[standard(feat[k][idx],n) for k in ['s','v','flow']]
        for j in range(ncol):
            s=select(z[0],j,ncol)
            v=select(z[1],j,ncol)
            f=z[2][:,j,:]
            blocks=build_blocks(s,v,f,n)
            full=np.column_stack(blocks)
            stop=np.cumsum([a.shape[1] for a in blocks])
            ends=dict(rv=stop[1],linear=stop[2],mix3=stop[5],mix4=stop[6])
            yj=y[:,j]
            for k,a in gram_predict(full,yj,n,ends).items():out[k][test,j]=a
            nf=np.column_stack([blocks[a] for a in [0,1,3]])
            out['no_flow'][test,j]=gram_predict(nf,yj,n,{'v':nf.shape[1]})['v']
            # Diagnostic: preserve the original price features, then add flow and mixed terms.
            ownbase=select(base['prior'],j,ncol).reshape(len(idx),-1)
            aug=np.column_stack([ownbase]+blocks[2:])
            out['prior_enriched'][test,j]=gram_predict(aug,yj,n,{'v':aug.shape[1]})['v']
            if keep_diagnostics and j==0 and (nfit%25==0 or origin+5>=len(d)):
                raw=np.column_stack((np.ones(n),full[:n],yj-yj.mean()))
                g=raw.T@raw/n
                eigen=np.linalg.eigvalsh(g)
                assert eigen[0]>-1e-8
                details.append(dict(h=h,origin=d[origin],dimension=len(g),rank=int(np.sum(eigen>1e-8)),
                     minimum=float(eigen.min()),maximum=float(eigen.max()),n=n,
                     columns={k:int(vv) for k,vv in ends.items()}))
                last_gram=g
            nfit+=1
    out.update(maps)
    out.update(feat['sorts'])
    out['actual']=target
    out['delayed']=np.vstack((target[1:],np.full((1,ncol),np.nan)))
    if name!='fund':
        intra=matrix(p,['intra_'+k for k in SOURCES[name]])
        out['next_intra']=np.vstack((intra[1:],np.full((1,ncol),np.nan)))
    out['date']=d
    out['codes']=np.array(SOURCES[name])
    out['state']=p['shock_'+MARKET]
    out['ownstate']=matrix(p,['shock_'+k for k in SOURCES[name]])
    out['flow_latest']=feat['flow'][:,:,0]
    save_name=f'{name}_{variant}_{h}'
    np.savez_compressed(P/(save_name+'.npz'),**out)
    write(save_name+'_clock.csv',clocks)
    if keep_diagnostics:
        save(save_name+'_gram.json',details)
        if h==5:np.save(P/(save_name+'_gram.npy'),last_gram,allow_pickle=False)
    use=np.isfinite(out[method_names[-1]]).all(1)
    assert np.array_equal(use,out['fit']>=0)
    valid=use&np.isfinite(target).all(1)&(np.arange(len(d))+h<len(d)-1)
    if name!='fund':
        for v in feat['sorts'].values():valid&=np.isfinite(v).all(1)
    print(save_name,'models',len(method_names),'valid',valid.sum(),'shocks',int(out['state'][valid].sum()),
          'latest',d[use][-1],flush=True)
    if name=='fund':
        rows=[]
        for t in np.flatnonzero(use):
            rows.append(dict(h=h,day=d[t],fit=d[out['fit'][t]],last_label=d[out['last'][t]],
                flow_end=d[t-feat['lag']] if not ref else '',market_shock=out['state'][t],
                end=d[t+h] if t+h<len(d) else '',actual=target[t,0] if t+h<len(d) else '',
                **{k:out[k][t,0] for k in method_names}))
        write(save_name+'.csv',rows)

def run(name,variant,hs):
    d,p=read_panel()
    feat=features(d,p,name,variant)
    for h in hs:
        clock=time.monotonic()
        predict(d,p,name,variant,h,feat,keep_diagnostics=(variant=='strict'))
        print('single-thread second count',round(time.monotonic()-clock,2),flush=True)

if __name__=='__main__':
    if len(sys.argv)>1:
        run(sys.argv[1],sys.argv[2],[int(q) for q in sys.argv[3:]] or HS)
    else:
        for sample in ['fund','stock','external']:
            for version in ['reference','strict','partial','same_day']:
                if sample=='external' and version=='reference':continue
                hs=HS if version in ['reference','strict'] and sample!='external' else [5]
                run(sample,version,hs)
