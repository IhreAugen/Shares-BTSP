"""Large-move regimes. Dates are never selected by fitted forecast performance."""
from common import np, P, write, save, daily, SEED, B
from assemble import read_panel, SECTORS, EQUITIES, MARKET, OLD, CFG, matrix
from edges import resample_weights

LAGS=CFG['lead_lags']
PERIODS=[('20170101','20201231'),('20210101','20231231'),('20240101',OLD)]
PANEL=SECTORS+EQUITIES
EDGES=[(i,j) for i in range(10) for j in range(10,40)]+[(j,i) for i in range(10) for j in range(10,40)]

def slope(x,j):
    """OLS slope and leave-one-out influences, aligned over six destination days."""
    design=np.column_stack([np.ones(len(x)),x[:,:3]])
    response=x[:,3:]
    inv=np.linalg.inv(design.T@design)
    proj=design@inv
    coef=proj.T@response
    residual=response-design@coef
    partial=x[:,2]-design[:,:3]@np.linalg.lstsq(design[:,:3],x[:,2],rcond=None)[0]
    rho=(partial@response)/(np.linalg.norm(partial)*np.linalg.norm(residual+np.outer(partial,coef[3]),axis=0))
    lev=(proj*design).sum(1)
    assert np.max(lev)<1-1e-8
    # b - b_{-i}; HC3 protects against isolated high leverage days.
    inf=proj[:,3:4]*residual/(1-lev[:,None])
    inf-=inf.mean(0)
    return coef[3],rho,inf,float(np.max(lev))

def joint_rows(d,p,period):
    """Use the same dated stack across the 40 instruments for the main diagnostic."""
    lo,hi=period
    h=max(LAGS)
    ret=daily(matrix(p,PANEL+[MARKET]))
    state=matrix(p,['shock_'+k for k in PANEL+[MARKET]])
    cal=np.flatnonzero((d[:-h]>=lo)&(d[h:]<=hi))
    complete=np.lib.stride_tricks.sliding_window_view(np.isfinite(ret).all(1),h+1).all(1)
    sel=complete[cal]&np.isfinite(state[cal,-1])
    t=cal[sel]
    today=ret[t]
    lead=ret[t[:,None]+LAGS,:-1]
    # Actual centered PSD block, on the same observations across all dates and targets.
    gs={}
    for regime in (0,1):
        dat=np.column_stack((today,lead.reshape(len(t),-1)))[state[t,-1]==regime]
        g=np.cov(dat.T,ddof=0)
        e=np.linalg.eigvalsh(g)
        assert e.min()>-1e-8
        gs[str(regime)]=dict(n=len(dat),columns=len(g),rank=int((e>1e-8).sum()),min_eigenvalue=float(e.min()))
    return cal,sel,today,lead,state[t],gs

def estimate(rows,kind,final):
    cal,sel,today,future,state,gs=rows
    if final:
        bias=resample_weights(np.ones(len(cal),bool),20)[:,sel]*len(cal)-1
        maxima=np.zeros(B)
    values=[]
    for start in range(0,len(EDGES),12):
        scores=[]
        chunk=[]
        for src,dst in EDGES[start:start+12]:
            status=state[:,src if kind=='source' else -1]
            a=np.column_stack((today[:,-1],today[:,dst],today[:,src],future[:,:,dst]))
            info=[]
            influence=np.zeros((len(a),len(LAGS),2))
            for g in (0,1):
                valid=status==g
                coef,rho,inf,lev=slope(a[valid],src)
                info.append((int(valid.sum()),coef,rho,lev))
                influence[valid,:,g]=inf
            jump=info[1][1]-info[0][1]
            for k,h in enumerate(LAGS):
                row=dict(source=PANEL[src],target=PANEL[dst],lag=h,
                  direction='sector_first' if src<10 else 'stock_first',
                  n_calm=info[0][0],n_shock=info[1][0],
                  b_calm=info[0][1][k],b_shock=info[1][1][k],delta=jump[k],
                  rho_calm=info[0][2][k],rho_shock=info[1][2][k],max_hat_shock=info[1][3])
                chunk.append(row)
            if final:
                scores.append(np.stack((influence[:,:,1],influence[:,:,1]-influence[:,:,0]),axis=-1).reshape(len(a),-1))
        if final:
            draws=bias@np.column_stack(scores)
            se=draws.std(0,ddof=1)
            maxima=np.maximum(maxima,np.max(np.abs(draws/se),axis=1))
            for row,(s1,s2) in zip(chunk,se.reshape(-1,2)):
                row.update(se_shock=s1,se_delta=s2)
        values.extend(chunk)
    return values,(maxima if final else None)

def run():
    d,p=read_panel()
    summary={}
    sets={}
    peaks=[]
    rows_by_period=[joint_rows(d,p,s) for s in PERIODS]
    summary['gram_diagnostics']=[rows[-1] for rows in rows_by_period]
    for kind in ['market','source']:
        by=[]
        for i,rows in enumerate(rows_by_period):
            results,peaks0=estimate(rows,kind,i==2)
            by.append(results)
        peaks.append(peaks0)
        for a,b,c in zip(*by):
            for key in ('source','target','lag'):assert a[key]==b[key]==c[key]
            for prefix,row in [('early',a),('middle',b)]:
                for key in ('n_shock','n_calm','b_shock','b_calm','delta','rho_calm','rho_shock'):
                    c[prefix+'_'+key]=row[key]
        sets[kind]=by[-1]
    maxima=np.maximum(*peaks)
    q=float(np.quantile(maxima,.95,method='higher'))
    summary.update(critical_95=q,tests=len(EDGES)*len(LAGS)*2*2)
    full=[]
    for kind,rows in sets.items():
        for r in rows:
            r['shock_type']=kind
            for suffix,value,se in [('shock',r['b_shock'],r['se_shock']),('delta',r['delta'],r['se_delta'])]:
                r['low_'+suffix]=value-q*se
                r['high_'+suffix]=value+q*se
                r['padj_'+suffix]=float((1+np.count_nonzero(maxima>=abs(value/se)))/(B+1))
            r['stable_delta']=bool(r['delta']*r['early_delta']>0 and r['delta']*r['middle_delta']>0)
            r['amplified']=bool(abs(r['b_shock'])>abs(r['b_calm']))
            r['confirmed']=bool(r['stable_delta'] and r['amplified'] and r['padj_shock']<=.05 and r['padj_delta']<=.05)
        full.extend(rows)
        summary[kind]=dict(n=len(rows),adjusted_shock=sum(v['padj_shock']<=.05 for v in rows),
             adjusted_delta=sum(v['padj_delta']<=.05 for v in rows),stable=sum(r['stable_delta'] for r in rows),
             amplified_confirmed=sum(r['confirmed'] for r in rows),
             min_shock=min(rows,key=lambda r:r['padj_shock']),min_delta=min(rows,key=lambda r:r['padj_delta']),
             n_shock_range=[min(x['n_shock'] for x in rows),max(x['n_shock'] for x in rows)])
    write('regime_edges.csv',full)
    table=[]
    for kind,rows in sets.items():
        for direction in ['sector_first','stock_first']:
            for h in LAGS:
                subset=[r for r in rows if r['direction']==direction and r['lag']==h]
                def med(key):return float(np.median([abs(v[key]) for v in subset]))
                def concordance(key):
                    x=np.array([r['middle_'+key] for r in subset])
                    y=np.array([r[key] for r in subset])
                    return float(np.corrcoef(x,y)[0,1])
                table.append(dict(shock_type=kind,direction=direction,h=h,
                    median_abs_calm=med('rho_calm'),median_abs_shock=med('rho_shock'),
                    replication_delta=concordance('delta'),replication_shock=concordance('b_shock'),
                    discoveries=sum(v['confirmed'] for v in subset)))
    write('regime_by_lag.csv',table)
    save('regime_summary.json',summary)
    print('state Gram',summary['gram_diagnostics'],'q',q)
    for k in ['market','source']:
        x=summary[k]
        print(k,x['adjusted_shock'],x['adjusted_delta'],x['amplified_confirmed'],x['n_shock_range'],
              x['min_delta']['source'],x['min_delta']['target'],x['min_delta']['padj_delta'])

if __name__=='__main__':run()
