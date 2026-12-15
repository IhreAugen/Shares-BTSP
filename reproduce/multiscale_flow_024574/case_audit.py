"""Influential-event audit of the initial mixed-screen discoveries. Explicit ridge verification."""
from common import P,np,daily,write,save
from mixed_edges import inputs,forecasts,LAGS,PERIODS,read_panel,MARKET
import csv

def independent_pred(a,src,dst,j):
    # Direct augmented least squares only on the chosen signal pair. Uses stored primitive S,V,F.
    n=a['n']
    f=a['f'][:,j,:]
    def z(x):
        return (x-x[:n].mean(0))/np.maximum(1e-12,x[:n].std(0))
    def terms(i):
        s,v=a['s'][:,i,:],a['v'][:,i,:]
        return np.column_stack((s,v,z(s*v),z(s*f),z(v*f),z(s*v*f)))
    controls=np.column_stack((terms(-1),terms(dst),f))
    extra=terms(src)
    y=a['y'][:n,:,dst]
    beta_y=y-y.mean(0)
    def predict(width):
        w=np.column_stack((controls,extra[:,:width]))
        k=w.shape[1]
        mat=np.vstack((w[:n],np.sqrt(n)*np.eye(k)))
        vec=np.vstack((beta_y,np.zeros((k,len(LAGS)))))
        coef=np.linalg.lstsq(mat,vec,rcond=None)[0]
        return y.mean(0)+w[n:]@coef
    return np.stack([predict(s) for s in (0,6,15,18)],axis=-1)

def diagnostics():
    d,p=read_panel()
    summary=[]
    all_days=[]
    for name in ['stock','external']:
        with (P/f'mixed_edges_{name}.csv').open() as fp:
            candidates=[r for r in csv.DictReader(fp) if r['confirmed']=='True']
        a=inputs(d,p,name,(PERIODS[0][0],PERIODS[1][1]),PERIODS[2])
        t=a['t']
        for r in candidates:
            src,dst=[a['codes'].index(r[q]) for q in ['source','target']]
            stock=min(src,dst)
            h=int(r['lag'])
            k=LAGS.index(h)
            event=a['state'][:,src if r['kind']=='source' else -1]==1
            pred=independent_pred(a,src,dst,stock)
            y=a['y'][a['n']:,:,dst]
            loss=(pred-y[:,:,None])**2
            expected=forecasts(a,src,dst,stock)
            err=float(np.max(abs(loss-expected)))
            assert err<1e-8
            key=r['source']+'_'+r['target']+'_'+r['kind']+'_'+r['lag']
            raw=loss[:,k,:]
            imp=raw[:,0]-raw[:,3]
            base=(y[:,k]**2)
            periods={'all_event':event,'ordinary':~event}
            for year in ['2024','2025','2026']:
                periods[year]=event&np.char.startswith(d[t],year)
            periods['2025-26']=event&(d[t]>='20250101')
            # Exclude every observation with any overlap of its features or prediction with the cluster.
            periods['exclude_shock_cluster']=event&((d[t+h]<'20240924')|(d[t-20]>'20241018'))
            periods['remove_largest_gain']=event&(t!=t[event][np.argmax(imp[event])])
            market=daily(p[MARKET])
            periods['up']=event&(market[t]>0)
            periods['down']=event&(market[t]<0)
            for tag,mask in periods.items():
                vals=raw[mask].mean(0)
                summary.append(dict(candidate=key,group=tag,n=int(mask.sum()),
                    gain_pct=100*(1-vals[3]/vals[0]),gain_vs_signal_linear_pct=100*(1-vals[3]/vals[1]),
                    fourth_vs_third_pct=100*(1-vals[3]/vals[2]),gain_vs_zero_pct=100*(1-vals[3]/base[mask].mean()),
                    n_better=int((imp[mask]>0).sum()),hits=int((y[mask,k]*pred[mask,k,3]>0).sum()),
                    baseline_hits=int((y[mask,k]*pred[mask,k,0]>0).sum()),max_abs_lstsq_loss_error=err))
            for u in np.flatnonzero(event):
                all_days.append(dict(candidate=key,day=d[t[u]],target_day=d[t[u]+h],actual=y[u,k],
                     home=pred[u,k,0],linear=pred[u,k,1],third=pred[u,k,2],full=pred[u,k,3],
                     improvement_pp2=imp[u],share=imp[u]/imp[event].sum()))
    if summary:
        write('candidate_stress.csv',summary)
        write('candidate_events.csv',all_days)
        print('event audit',len(all_days),'max loss difference',max(r['max_abs_lstsq_loss_error'] for r in summary))

if __name__=='__main__':diagnostics()
