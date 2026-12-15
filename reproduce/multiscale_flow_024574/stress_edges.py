"""Audit the full mixed pair screen with exact OOS resampling, not its influence approximation."""
import csv
from common import P,np,B,save,write
from mixed_edges import inputs,forecasts,LAGS,PERIODS,read_panel,resample_weights

def statistics(err,flags,w):
    # err dates x pairs x lags x 2, two losses for one pair each date.
    n,p,m,_=err.shape
    weight=np.vstack((np.ones((1,n)),w))
    scores=[]
    for take in [flags,~flags]:
        z=weight@(err*take[:,:,None,None]).reshape(n,-1)
        z=z.reshape(B+1,p,m,2)
        count=weight@take.astype(float)
        assert count.min()>0 and z.min()>0
        scores.append(np.stack(((1-z[...,1]/z[...,0])*100,
                                (z[...,0]-z[...,1])/count[:,:,None]),axis=-1))
    return np.stack((scores[0],scores[0]-scores[1]),axis=-1)

def max_boot(a,w,label):
    n=len(a['st'])
    with (P/f'mixed_edges_{label}.csv').open() as fp:raw=list(csv.DictReader(fp))
    results=[]
    maximum=np.zeros((B,2))
    batch=[]
    delta=0.
    for side in ['sector_first','stock_first']:
        for sector in range(n,n+10):
            for stock in range(n):
                src,dst=(sector,stock) if side=='sector_first' else (stock,sector)
                err=forecasts(a,src,dst,stock)[:,:,[0,3]]
                for kind in ['market','source']:
                    mask=a['state'][:,src if kind=='source' else -1]==1
                    batch.append((err,mask))
                if len(batch)<12 and len(results)+len(batch)*len(LAGS)<len(raw):continue
                z=statistics(np.stack([x for x,y in batch],1),np.column_stack([y for x,y in batch]),w)
                z=z.reshape(B+1,-1,2,2)
                se=z[1:].std(0,ddof=1)
                assert se.min()>0
                mx=np.amax(abs(z[1:]-z[0])/se,axis=(1,3))
                maximum=np.maximum(maximum,mx)
                qs=np.quantile(z[1:],[.025,.975],axis=0)
                for j in range(z.shape[1]):
                    r=raw[len(results)]
                    row={k:r[k] for k in ['sample','source','target','lag','kind','side','early_event','early_jump','confirmed']}
                    for f,name in enumerate(['ratio','raw']):
                        for g,key in enumerate(['event','jump']):
                            q=name+'_'+key
                            row[q]=z[0,j,f,g]
                            row[q+'_se']=se[j,f,g]
                            row[q+'_lo']=qs[0,j,f,g]
                            row[q+'_hi']=qs[1,j,f,g]
                            if f==0:delta=max(delta,abs(float(r[key])-row[q]))
                    results.append(row)
                batch=[]
    assert len(results)==len(raw) and delta<1e-8
    report=dict(n_columns=len(results)*2,max_recomputed_skill_error=delta,block=20)
    for f,name in enumerate(['ratio','raw']):
        threshold=np.quantile(maximum[:,f],.95,method='higher')
        for r in results:
            for tag in ['event','jump']:
                q=name+'_'+tag
                r[q+'_sim_lo']=r[q]-threshold*r[q+'_se']
                r[q+'_sim_hi']=r[q]+threshold*r[q+'_se']
                r[q+'_padj']=float((1+sum((maximum[:,f]>=abs(r[q]/r[q+'_se'])).tolist()))/(B+1))
            r[name+'_pass']=bool(r[name+'_event_sim_lo']>0 and r[name+'_jump_sim_lo']>0 and
                  float(r['early_event'])>0 and float(r['early_jump'])>0)
        report[name]=dict(critical=float(threshold),positive_event=int(sum(r[name+'_event_sim_lo']>0 for r in results)),
             positive_jump=int(sum(r[name+'_jump_sim_lo']>0 for r in results)),
             passed=sum(r[name+'_pass'] for r in results))
    write(f'exact_boot_{label}.csv',results)
    save(f'exact_boot_{label}.json',report)
    print(label,report,flush=True)

def run():
    d,p=read_panel()
    for sample in ['stock','external']:
        a=inputs(d,p,sample,(PERIODS[0][0],PERIODS[1][1]),PERIODS[2])
        w=resample_weights(np.ones(len(a['grid']),bool),20)[:,a['t']-a['grid'][0]]
        max_boot(a,w,sample)

if __name__=='__main__':run()
