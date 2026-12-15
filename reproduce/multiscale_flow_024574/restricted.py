"""Post-primary diagnostics. Remove the ten sectors, or match effective df without tuning on outcomes."""
from moments import (P, np, read_panel, features, decide_windows, standard, select,
                     build_blocks, gram_predict, write, HS, SOURCES)
from scipy.optimize import brentq
from scipy.linalg import eigvalsh

HOME=['rv_home','linear_home','mix3_home','mix4_home']
DIAG=HOME+['df_matched']

def spectrum(x):
    a=x if x.shape[0]<=x.shape[1] else x.T
    ev=eigvalsh(a@a.T/len(x),check_finite=False,overwrite_a=True)
    assert ev[0]>-1e-8
    return np.maximum(ev,0)

def dof(ev,reg):
    return (ev/(ev+reg)).sum()

def compare(d,p,name,h):
    feat=features(d,p,name,'strict')
    base=f'{name}_strict_{h}'
    with np.load(P/(base+'.npz')) as a:
        fit,price=a['fit'],a['actual']
    ncol=feat['n']
    logs=[]
    out={k:np.full_like(price,np.nan) for k in DIAG}
    for origin,train,test,y in decide_windows(d,feat,h,name):
        assert (fit[test]==origin).all()
        idx=np.r_[train,test]
        n=len(train)
        z=[standard(feat[k][idx],n) for k in ['s','v','flow']]
        for j in range(ncol):
            s=select(z[0],j,ncol)
            v=select(z[1],j,ncol)
            f=z[2][:,j,:]
            keep=np.r_[np.arange(s.shape[1]-11),s.shape[1]-1]
            home=build_blocks(s[:,keep],v[:,keep],f,n)
            ends=np.cumsum([a.shape[1] for a in home])
            preds=gram_predict(np.column_stack(home),y[:,j],n,dict(zip(HOME,ends[[1,2,5,6]])))
            for k,q in preds.items():out[k][test,j]=q
            full=build_blocks(s,v,f,n)
            x=np.column_stack(full)
            q=sum(a.shape[1] for a in full[:3])
            # Effective degrees of freedom exclude the common unpenalized intercept.
            small_df=dof(spectrum(x[:n,:q]),1)
            ev=spectrum(x[:n])
            full_df=dof(ev,1)
            lam=brentq(lambda a:dof(ev,a)-small_df,1.,1e5)
            error=abs(dof(ev,lam)-small_df)
            assert error<1e-8 and lam>=1
            scaled=x/np.sqrt(lam)
            out['df_matched'][test,j]=gram_predict(scaled,y[:,j],n,{'r':x.shape[1]})['r']
            logs.append(dict(fit=d[origin],code=SOURCES[name][j],n=n,columns=x.shape[1],base_df=small_df,
                     full_df=full_df,matched_lambda=lam,residual=error))
    for x in out.values():assert np.array_equal(np.isfinite(x).all(1),fit>=0)
    write(base+'_df.csv',logs)
    np.savez_compressed(P/(base+'_diagnostics.npz'),**out)
    print(name,h,len(logs),np.median([[r[k] for k in ['base_df','full_df','matched_lambda']] for r in logs],axis=0),flush=True)

if __name__=='__main__':
    d,p=read_panel()
    for name in SOURCES:
        for h in HS if name=='fund' else [5]:
            compare(d,p,name,h)
