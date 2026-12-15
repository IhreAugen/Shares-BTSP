"""Post-hoc shock concentration checks on the complete and restricted five-day histories."""
from supplement_scores import get_tab
from scoring import P,np,B,OOS,FSTART,OLD,eligible,table,resample,band,write,save,block_means
from common import daily
from assemble import read_panel,MARKET
from evaluate import point

def run():
    dates,p=read_panel()
    market=daily(p[MARKET])
    start=np.searchsorted(dates,FSTART)
    count=np.searchsorted(dates,OLD)-start
    frame=[]
    details=[]
    snaps=[]
    tests={}
    for tag in ['units','strict']:
        r,names=get_tab('fund',tag,5)
        methods=['rv','linear','lag','prior','qlib','buckets','mix3','mix4','fourth','no_flow','rank_mix4']
        t=eligible(r,names,5)
        flag=r['state'][t]==1
        event=t[flag]
        # Overlapping 5-day return windows share at least one trading-day return.
        cluster=np.cumsum(np.r_[True,np.diff(event)>=5])
        greedy=[]
        for j in event:
            if not greedy or j-greedy[-1]>=5:greedy.append(j)
        assert np.all(np.diff(greedy)>=5)
        cases={'events':event,'ordinary':t[~flag],'first_of_cluster':event[np.r_[True,np.diff(event)>=5]],
               'nonoverlap':np.array(greedy),'shock_up':event[market[event]>0],'shock_down':event[market[event]<0],
               'first_half':t[flag&(np.arange(len(t))<len(t)//2)],'second_half':t[flag&(np.arange(len(t))>=len(t)//2)]}
        for ix,x in enumerate(event):
            snaps.append(dict(variant=tag,day=dates[x],end=dates[x+5],market_pp=market[x],cluster=cluster[ix],
                  nonoverlap=int(x in greedy),actual=r['actual'][x,0],**{k:r[k][x,0] for k in methods}))
        for name,ix in cases.items():
            y=r['actual'][ix,0]
            for k in methods:
                x=r[k][ix,0]
                frame.append(dict(variant=tag,subset=name,model=k,n=len(ix),correct=int((x*y>0).sum()),
                     down=int((y<0).sum()),rmse=np.sqrt(((x-y)**2).mean()),zero=np.sqrt((y*y).mean()),
                     corr=np.corrcoef(x,y)[0,1],accuracy=(x*y>0).sum()/(y!=0).sum()))
        for label,ix in [('all',t),('event',event),('calm',t[~flag])]:
            for k in methods:
                y=r['actual'][ix,0]
                x=r[k][ix,0]
                a=np.zeros((count,5))
                a[ix-start]=np.column_stack(((x*y>0),(y<0),(y!=0),y*y,(y-x)**2))
                draws=np.vstack((a.mean(0),block_means(a,20)))
                assert np.min(draws[:,2:4])>0
                hit=draws[:,0]/draws[:,2]
                control=draws[:,1]/draws[:,2]
                gain=hit-control
                skill=1-draws[:,4]/draws[:,3]
                for metric,stat in [('accuracy',hit),('over_down',gain),('skill_zero',skill)]:
                    details.append(dict(variant=tag,subset=label,model=k,metric=metric,**band(stat)))
        allscores={}
        m=table(r,methods,t,True)
        for label,take in [('shock',flag),('calm',~flag)]:
            allscores[label]=resample(m[take],t[take]-start,count,20,methods,True)
        for k in methods:
            for q in ['accuracy','corr','skill_zero']:
                value=allscores['shock'][k][q]-allscores['calm'][k][q]
                tests[(tag,k,q,'shock_minus_calm')]=value
                for b in ['prior','qlib']:
                    if k!=b:tests[(tag,k,q,'shock_minus_'+b)]=allscores['shock'][k][q]-allscores['shock'][b][q]
    write('event_clusters.csv',snaps)
    write('event_subsets.csv',frame)
    write('event_intervals.csv',details)
    z=np.column_stack(list(tests.values()))
    ok=np.isfinite(z[1:]).all(1)
    se=z[1:][ok].std(0,ddof=1)
    # A constant paired difference (e.g. identical hits) has no studentized statistic.
    active=se>1e-12
    scores=np.max(abs(z[1:][ok][:,active]-z[0,active])/se[active],axis=1)
    cut=float(np.quantile(scores,.95,method='higher'))
    rows=[]
    for (tag,k,metric,comparison),v,s,tested in zip(tests,z.T,se,active):
        r=dict(variant=tag,model=k,metric=metric,comparison=comparison,**band(v),
            count_family=int(active.sum()),simultaneous_draws=len(scores),sim_lo='',sim_hi='',adjusted_p='')
        if tested:
            r.update(sim_lo=v[0]-cut*s,sim_hi=v[0]+cut*s,adjusted_p=(1+(scores>=abs(v[0]/s)).sum())/(1+len(scores)))
        rows.append(r)
    write('event_differences.csv',rows)
    print('adjusted event contrasts',int(active.sum()),len(scores),cut)
if __name__=='__main__':run()
