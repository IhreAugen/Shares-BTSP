"""A separate quadratic lifting. Every entry of its joint Gram has degree at most four."""
from moments import (P,np,read_panel,features,decide_windows,standard,select,build_blocks,gram_predict,write,
                     daily,HS,save,SOURCES)
from fund_shares import units
from scipy.linalg import solve

def project(x,f,y,n,diagnose=False):
    """Predict centered Y and F_i*(Y-mean). At test time reconcile them along [1,f]."""
    z=x[:n]
    axis=np.column_stack((np.ones(len(f)),f))
    right=axis[:n]*(y-y.mean())[:,None]
    rhs_mean=right.mean(0)
    moments=z.T@z/n
    joint=z.T@(right-rhs_mean)/n
    beta=solve(moments+np.eye(len(moments)),joint,assume_a='pos')
    v=rhs_mean+x[n:]@beta
    direction=axis[n:]
    est=y.mean()+(direction*v).sum(1)/(direction**2).sum(1)
    diag=None
    if diagnose:
        raw=np.column_stack((np.ones(n),z,right))
        gram=raw.T@raw/n
        ev=np.linalg.eigvalsh(gram)
        assert ev.min()>-1e-8
        diag=dict(dimension=len(gram),rank=int((ev>1e-8).sum()),minimum=float(ev.min()),
                  maximum=float(ev.max()),regressors=z.shape[1],targets=axis.shape[1])
    return est,y.mean()+v[:,0],diag

def combine(block1,block2):
    """Share the price, volatility and S*V columns, retain F, SF, VF and SVF for each flow."""
    return [block1[0],block1[1],np.column_stack((block1[2],block2[2])),block1[3],
        np.column_stack((block1[4],block2[4])),np.column_stack((block1[5],block2[5])),
        np.column_stack((block1[6],block2[6]))]

def extra_forecasts(blocks,y,n):
    x=np.column_stack(blocks)
    dims=np.cumsum([w.shape[1] for w in blocks])
    return gram_predict(x,y,n,dict(linear=dims[2],mix3=dims[5],mix4=dims[6]))

def compute(d,p,feat,sample,tag,h,share_feat=None):
    fund=sample=='fund'
    m=len(SOURCES[sample])
    base=f'{sample}_{tag}_{h}'
    with np.load(P/(base+'.npz')) as raw:ref={q:raw[q] for q in ['actual','mix3','fit']}
    channels=['pressure','shares','both'] if share_feat is not None else [tag]
    names=['fourth']+([i+'_'+k for i in ['shares','both'] for k in ['linear','mix3','mix4','fourth']] if share_feat else [])
    out={k:np.full_like(ref['actual'],np.nan) for k in names}
    maxerr=0.
    diagnostics=[]
    for u,(origin,train,test,y) in enumerate(decide_windows(d,feat,h,sample)):
        n=len(train)
        idx=np.r_[train,test]
        assert np.all(ref['fit'][test]==origin)
        primitive=[standard(feat[q][idx],n) for q in ['s','v','flow']]
        for j in range(m):
            s,v=[select(z,j,m) for z in primitive[:2]]
            fy=primitive[2][:,j]
            q0=build_blocks(s,v,fy,n)
            if share_feat is not None:
                f2=standard(share_feat['flow'][idx,j],n)
                q2=build_blocks(s,v,f2,n)
            for number,ch in enumerate(channels):
                if number==0:
                    blocks=q0
                    flow=fy
                    prefix=''
                    expected=ref['mix3'][test,j]
                else:
                    flow=f2 if number==1 else np.column_stack((fy,f2))
                    blocks=q2 if number==1 else combine(q0,q2)
                    prefix=ch+'_'
                    extra=extra_forecasts(blocks,y[:,j],n)
                    for k,z in extra.items():out[prefix+k][test,j]=z
                    expected=extra['mix3']
                estimate,third,gram=project(np.column_stack(blocks[:6]),flow,y[:,j],n,
                       diagnose=(j==0 and (u%25==0 or origin+5>=len(d))))
                if gram:diagnostics.append(dict(sample=sample,h=h,flow=ch,fit=d[origin],**gram))
                maxerr=max(maxerr,float(abs(third-expected).max()))
                out[prefix+'fourth'][test,j]=estimate
    assert maxerr<1e-9
    for key,v in out.items():assert np.array_equal(np.isfinite(v).all(1),ref['fit']>=0)
    np.savez_compressed(P/(base+'_lift.npz'),**out)
    print('degree 4',base,'third check',maxerr,flush=True)
    return diagnostics

def run():
    d,p=read_panel()
    q={**p,'f_159221':daily(units(d)[0])}
    uf=features(d,q,'fund','units')
    diag=[]
    for sample in SOURCES:
        feat=features(d,p,sample,'strict')
        for h in HS if sample=='fund' else [5]:
            diag.extend(compute(d,p,feat,sample,'strict',h,uf if h==5 and sample=='fund' else None))
            if sample=='fund':diag.extend(compute(d,q,uf,sample,'units',h))
    write('fourth_gram.csv',diag)
if __name__=='__main__':run()
