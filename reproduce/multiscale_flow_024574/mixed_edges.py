"""Additional predictive lead test. No link or delay is selected to fit any other forecast."""
from common import P, np, daily, B, write, save, block_means
from moments import read_panel, features, SOURCES, MARKET, SECTORS, matrix, standard, build_blocks, OLD
from regimes import LAGS, PERIODS
from edges import resample_weights
from evaluate import simultaneous
from scipy.linalg import cholesky, solve_triangular

def pair_model(s,v,f,y,n,src,dst):
    # Controls know target, broad market, stock order imbalance, all matched interactions.
    # Nested tests add only source information, including its interactions with that same imbalance.
    home=build_blocks(s[:,[dst,-1]],v[:,[dst,-1]],f,n)
    b=build_blocks(s[:,[src]],v[:,[src]],f,n)
    parts=[np.column_stack(home),np.column_stack(b[:2]),np.column_stack(b[3:6]),b[6]]
    x=np.column_stack(parts)
    ends=np.cumsum([r.shape[1] for r in parts])
    z=x[:n]
    mu=y.mean(0)
    gram=z.T@z/n+np.eye(x.shape[1])
    low=cholesky(gram,lower=True)
    lhs=solve_triangular(low,z.T@(y-mu)/n,lower=True)
    rhs=solve_triangular(low,x[n:].T,lower=True)
    return np.stack([mu+rhs[:e].T@lhs[:e] for e in ends],axis=-1)

def inputs(d,p,sample,train_period,test_period):
    st=SOURCES[sample]
    codes=st+SECTORS
    x=features(d,p,sample,'strict')
    R=daily(matrix(p,codes))
    h=max(LAGS)
    ok=x['valid'][:-h]&np.lib.stride_tricks.sliding_window_view(np.isfinite(R).all(1),h+1).all(1)
    def cal(period):return np.flatnonzero((d[:-h]>=period[0])&(d[h:]<=period[1]))
    pre=cal(train_period)
    train=pre[ok[pre]]
    grid=cal(test_period)
    test=grid[ok[grid]]
    assert train[-1]+h<test[0]
    ix=np.r_[train,test]
    state=matrix(p,['shock_'+k for k in codes+[MARKET]])[test]
    Y=R[ix[:,None]+LAGS]
    mats=[standard(x[k][ix],len(train)) for k in ['s','v','flow']]
    return dict(n=len(train),t=test,grid=grid,state=state,y=Y,s=mats[0],v=mats[1],f=mats[2],
                codes=codes,st=st,train=train)

def ratio(loss,hit):
    # E[(Y-hat)^2] improvement in percent vs restricted. Paired linearization for simultaneous inference.
    def group(mask):
        base=loss[:,:,0]*mask[:,None]
        full=loss[:,:,3]*mask[:,None]
        denom=base.sum(0)
        rel=full.sum(0)/denom
        return (1-rel)*100,(base*rel-full)*(100/denom)
    s1,v1=group(hit)
    s0,v0=group(~hit)
    return s1,s0,np.stack((v1,v1-v0),axis=-1)

def forecasts(a,src,dst,stock):
    n=a['n']
    y=a['y'][:,:,dst]
    pred=pair_model(a['s'],a['v'],a['f'][:,stock],y[:n],n,src,dst)
    return (pred-y[n:,:,None])**2

def compute(d,p,sample):
    early=inputs(d,p,sample,PERIODS[0],PERIODS[1])
    late=inputs(d,p,sample,(PERIODS[0][0],PERIODS[1][1]),PERIODS[2])
    n=len(late['st'])
    codes=late['codes']
    assert np.isfinite(late['state']).all() and np.isfinite(early['state']).all()
    outcomes=[]
    stats=[]
    acc={}
    grid=late['grid']
    w=resample_weights(np.ones(len(grid),bool),20)[:,late['t']-grid[0]]*len(grid)-1
    maxima=np.zeros(B)
    for side in ['sector_first','stock_first']:
        for kind in ['market','source']:
            acc[side,kind]=np.zeros((len(grid),2,len(LAGS),4))
        for sec in range(n,n+10):
            for stock in range(n):
                src,dst=(sec,stock) if side=='sector_first' else (stock,sec)
                loss=forecasts(late,src,dst,stock)
                prev=forecasts(early,src,dst,stock)
                for kind in ['market','source']:
                    col=-1 if kind=='market' else src
                    mask=late['state'][:,col]==1
                    prevmask=early['state'][:,col]==1
                    a,b,z=ratio(loss,mask)
                    c,e,_=ratio(prev,prevmask)
                    assert np.max(abs(z.sum(0)))<1e-8
                    for k,lag in enumerate(LAGS):
                        outcomes.append(dict(sample=sample,side=side,kind=kind,source=codes[src],target=codes[dst],
                             lag=lag,n_event=int(mask.sum()),n_calm=int((~mask).sum()),early_event=c[k],
                             early_calm=e[k],early_jump=c[k]-e[k],event=a[k],calm=b[k],jump=a[k]-b[k]))
                    for g in [0,1]:
                        take=mask==g
                        acc[side,kind][late['t'][take]-grid[0],g]+=loss[take]
                    stats.append(z.reshape(len(z),-1))
                    if len(stats)>=16 or len(outcomes)==n*10*2*2*len(LAGS):
                        draws=w@np.column_stack(stats)
                        se=draws.std(0,ddof=1)
                        maxima=np.maximum(maxima,np.max(abs(draws/se),axis=1))
                        for row,(se1,se2) in zip(outcomes[-len(stats)*len(LAGS):],se.reshape(-1,2)):
                            row.update(se_event=se1,se_jump=se2)
                        stats=[]
    assert not stats and all('se_jump' in r for r in outcomes)
    q=float(np.quantile(maxima,.95,method='higher'))
    for r in outcomes:
        for label in ['event','jump']:
            val,sd=r[label],r['se_'+label]
            r['sim_low_'+label]=val-q*sd
            r['sim_high_'+label]=val+q*sd
            r['padj_'+label]=float((1+(maxima>=abs(val/sd)).sum())/(B+1))
        r['confirmed']=bool(r['early_event']>0 and r['early_jump']>0 and
           r['sim_low_event']>0 and r['sim_low_jump']>0)
    write('mixed_edges_'+sample+'.csv',outcomes)
    # Secondary average-loss comparisons. Aggregate the same day across all pairs before resampling.
    tests={}
    for (side,kind),a in acc.items():
        vals=a.reshape(len(grid),-1)
        m=np.vstack((vals.mean(0),block_means(vals,20))).reshape(B+1,2,len(LAGS),4)
        for k,lag in enumerate(LAGS):
            for name,i,j in [('linear_vs_home',1,0),('third_vs_linear',2,1),('fourth_vs_third',3,2),
                            ('full_vs_home',3,0),('full_vs_linear',3,1)]:
                score=100*(1-m[:,:,k,i]/m[:,:,k,j])
                for reg,v in [('event',score[:,1]),('calm',score[:,0]),('jump',score[:,1]-score[:,0])]:
                    tests[(side,kind,lag,name,reg)]=v
    sim=simultaneous(tests)
    result=[]
    for key,z in tests.items():
        side,kind,h,name,reg=key
        _,sl,sh,padj=sim['estimates'][key]
        lo,hi=np.quantile(z[1:],[.025,.975])
        result.append(dict(sample=sample,side=side,kind=kind,lag=h,comparison=name,regime=reg,
                        improvement=z[0],lo=lo,hi=hi,sim_lo=sl,sim_hi=sh,padj=padj))
    write('mixed_pooled_'+sample+'.csv',result)
    report=dict(early_train=early['n'],early_validation=len(early['t']),late_train=late['n'],late_test=len(late['t']),
           market_shocks=int(late['state'][:,-1].sum()),n=len(outcomes),critical=q,
           event_positive_significant=sum(float(r['sim_low_event'])>0 for r in outcomes),
           jump_positive_significant=sum(float(r['sim_low_jump'])>0 for r in outcomes),
           confirmed=sum(r['confirmed'] for r in outcomes),pooled_critical=sim['critical'],pooled_tests=len(result))
    for comparison in ['full_vs_home','full_vs_linear','third_vs_linear','fourth_vs_third','linear_vs_home']:
        report[comparison]={}
        for reg in ['event','calm','jump']:
            group=[r for r in result if r['comparison']==comparison and r['regime']==reg]
            vals=[r['improvement'] for r in group]
            report[comparison][reg]=dict(positive=sum(float(x)>0 for x in vals),total=len(vals),
                min_pct=float(min(vals)),median_pct=float(np.median(vals)),max_pct=float(max(vals)),
                significant_positive=sum(float(r['sim_lo'])>0 for r in group),
                significant_negative=sum(float(r['sim_hi'])<0 for r in group))
    save('mixed_lead_'+sample+'.json',report)
    print(sample,report['n'],report['confirmed'],report['full_vs_home']['event'],report['full_vs_linear']['event'],flush=True)

if __name__=='__main__':
    d,p=read_panel()
    for sample in ['stock','external']:compute(d,p,sample)
