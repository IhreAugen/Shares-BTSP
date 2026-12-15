"""Repeat the late screen using a different usable calendar for each pair and lag."""
from regimes import np, P, read_panel, EDGES, LAGS, PERIODS, PANEL, B, matrix, daily, slope, save, write, MARKET
from edges import resample_weights

def run():
    d,p=read_panel()
    lo,hi=PERIODS[-1]
    cal=np.flatnonzero((d>=lo)&(d<=hi))
    ret=daily(matrix(p,PANEL+[MARKET]))
    state=matrix(p,['shock_'+k for k in PANEL+[MARKET]])
    bias=resample_weights(np.ones(len(cal),bool),20)*len(cal)-1
    maxstat=np.zeros(B)
    results=[]
    for kind in ('market','source'):
        for start in range(0,len(EDGES),12):
            all_if=[]
            subset=[]
            for src,dst in EDGES[start:start+12]:
                v=ret[:,[-1,dst,src]]
                ok=np.isfinite(v).all(1)
                flag=state[:,src if kind=='source' else -1]
                for lag in LAGS:
                    ix=cal[:-lag]
                    t=ix[np.lib.stride_tricks.sliding_window_view(ok,lag+1).all(1)[ix]]
                    tx=np.column_stack((v[t],ret[t+lag,dst]))
                    inf=np.zeros((len(cal),2))
                    vals=[]
                    for g in (0,1):
                        take=flag[t]==g
                        b,r,sc,_=slope(tx[take],src)
                        inf[t[take]-cal[0],g]=sc[:,0]
                        vals.append((int(take.sum()),b[0]))
                    all_if.append(np.column_stack((inf[:,1],inf[:,1]-inf[:,0])))
                    subset.append(dict(shock_type=kind,source=PANEL[src],target=PANEL[dst],lag=lag,
                        n_shock=vals[1][0],n_calm=vals[0][0],b_shock=vals[1][1],b_calm=vals[0][1],
                        delta=vals[1][1]-vals[0][1]))
            draws=bias@np.column_stack(all_if)
            se=draws.std(0,ddof=1)
            maxstat=np.maximum(maxstat,(abs(draws)/se).max(1))
            for r,(s1,s2) in zip(subset,se.reshape(-1,2)):
                r.update(se_shock=s1,se_delta=s2)
            results.extend(subset)
    assert len(results)==7200
    q=float(np.quantile(maxstat,.95,method='higher'))
    for r in results:
        for key,col in [('shock','b_shock'),('delta','delta')]:
            x,e=r[col],r['se_'+key]
            r[key+'_lo']=x-q*e
            r[key+'_hi']=x+q*e
            r['padj_'+key]=float((1+(maxstat>=abs(x/e)).sum())/(B+1))
    write('pair_dates.csv',results)
    summary=dict(critical=q,tests=2*len(results))
    for kind in ['market','source']:
        rows=[r for r in results if r['shock_type']==kind]
        counts=[r['n_shock']+r['n_calm'] for r in rows]
        summary[kind]=dict(range_all=[min(counts),max(counts)],min_p_delta=min(r['padj_delta'] for r in rows),
            min_p_shock=min(r['padj_shock'] for r in rows),hits_delta=sum(r['padj_delta']<=.05 for r in rows),
            hits_shock=sum(r['padj_shock']<=.05 for r in rows),hits_both=sum(max(r['padj_delta'],r['padj_shock'])<=.05 for r in rows))
    save('pair_dates_summary.json',summary)
    print(summary)

if __name__=='__main__':run()
