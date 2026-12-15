"""Post-hoc robustness only. Bound flow by its in-window mid-distribution. Never tune a threshold."""
from moments import (np,P,daily,features,read_panel,decide_windows,standard,select,build_blocks,SOURCES,save)
from fourth import extra_forecasts,project
from fund_shares import units

def rank_in_past(raw,n):
    x=raw.reshape(len(raw),-1)
    u=np.zeros_like(x)
    for j,col in enumerate(x.T):
        q=np.sort(col[:n])
        u[:,j]=(np.searchsorted(q,col,'left')+np.searchsorted(q,col,'right'))/n-1
    assert np.max(abs(u))<=1
    return u.reshape(raw.shape)

def fit_rank(d,p,feat,sample,tag,h=5):
    base=f'{sample}_{tag}_{h}'
    m=len(SOURCES[sample])
    with np.load(P/(base+'.npz')) as z:
        fit=z['fit']
    out={k:np.full_like(feat['price'],np.nan) for k in ['rank_linear','rank_mix3','rank_mix4','rank_fourth']}
    for origin,train,test,y in decide_windows(d,feat,h,sample):
        idx=np.r_[train,test]
        n=len(train)
        assert (fit[test]==origin).all()
        x=[standard(feat[k][idx],n) for k in ['s','v']]
        f=standard(rank_in_past(feat['flow'][idx],n),n)
        for j in range(m):
            blocks=build_blocks(select(x[0],j,m),select(x[1],j,m),f[:,j],n)
            preds=extra_forecasts(blocks,y[:,j],n)
            for name,z in preds.items():out['rank_'+name][test,j]=z
            fourth,third,_=project(np.column_stack(blocks[:6]),f[:,j],y[:,j],n)
            assert np.max(abs(third-preds['mix3']))<1e-9
            out['rank_fourth'][test,j]=fourth
    for v in out.values():assert np.array_equal(np.isfinite(v).all(1),fit>=0)
    np.savez_compressed(P/(base+'_rank.npz'),**out)
    print('training rank sensitivity',base,flush=True)

if __name__=='__main__':
    d,p=read_panel()
    u={**p,'f_159221':daily(units(d)[0])}
    fit_rank(d,u,features(d,u,'fund','units'),'fund','units')
    for name in SOURCES:fit_rank(d,p,features(d,p,name,'strict'),name,'strict')
