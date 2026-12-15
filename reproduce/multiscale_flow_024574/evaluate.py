"""Paired evaluation on common dates. All inference uses whole-date blocks."""
import csv
from common import P, np, save, write, block_means, OOS, B
from dataset import HORIZONS, GROUPS, EQUITIES, PLAN
from scipy.stats import rankdata

BASIC=['lag','qlib','prior','now','own','both','prior_plus','buckets']
TARGETS=BASIC+['sector_only','lag_stocks','mean']
STOCKS=BASIC+['roc5','rev20','mom12_1','alpha101']
FUND_PAIRS=[('lag',k) for k in ['qlib','prior','now','own']]+[('both','qlib'),('prior_plus','prior')]
STOCK_PAIRS=FUND_PAIRS+[('lag',k) for k in ['roc5','rev20','mom12_1','alpha101']]

def folder_rows(file):
    with (P/file).open() as fp:return list(csv.DictReader(fp))

def interval(v):
    return [float(v[0]),*np.quantile(v[1:],[.025,.975]).tolist()]

def boot(table,rows,n,block):
    """Retain gaps in calendar time. Row 0 is the observed estimate."""
    a=np.zeros((n,table.shape[1]+1))
    a[rows,0]=1
    a[rows,1:]=table
    val=np.vstack((a.mean(0),block_means(a,block)))
    assert np.min(val[:,0])>0
    return val[:,1:]/val[:,:1]

def simultaneous(tests):
    matrix=np.column_stack(list(tests.values()))
    se=matrix[1:].std(0,ddof=1)
    assert (se>0).all() and np.isfinite(matrix).all()
    maximum=(abs(matrix[1:]-matrix[0])/se).max(1)
    crit=float(np.quantile(maximum,.95,method='higher'))
    return dict(critical=crit,estimates={k:[float(x),float(x-crit*s),float(x+crit*s),
                  float((1+np.sum(maximum>=abs(x/s)))/(B+1))]
             for k,x,s in zip(tests,matrix[0],se)})

def fund_data():
    raw=folder_rows('fund_daily.csv')
    add=folder_rows('fund_extra.csv')
    assert len(raw)==len(add)
    for a,b in zip(raw,add):
        assert (a['day'],a['h'])==(b['day'],b['h'])
        a.update(b)
    return raw

def fund_metrics(y,pred):
    a=np.stack([pred,y,pred**2,y**2,pred*y,(pred-y)**2,(pred*y>0).astype(float),
         (y!=0).astype(float)],axis=-1)
    return a

def derived(v):
    p,y,p2,y2,py,se,c,n=v.T
    return dict(corr=(py-p*y)/np.sqrt((p2-p*p)*(y2-y*y)),rmse_pp=np.sqrt(se),
                accuracy=c/n,mse_pp2=se,skill_zero=1-se/y2)

def point(y,p):
    v=derived(fund_metrics(y,p).mean(0)[None,:])
    return dict(n=len(y),**{k:float(x[0]) for k,x in v.items()})

def fund():
    raw=fund_data()
    calendar=[r['day'] for r in raw if r['h']=='1' and r['actual']]
    family={}
    result={}
    for h in HORIZONS:
        allh=[r for r in raw if r['h']==str(h)]
        valid=[r for r in allh if r['actual']]
        idx=np.array([calendar.index(r['day']) for r in valid])
        n=len(valid)
        y=np.array([float(r['actual']) for r in valid])
        late=np.array([float(r['delayed']) for r in valid if r['delayed']])
        assert len(late)==n-1
        s=dict(n=n,first=valid[0]['day'],last=valid[-1]['day'],end=valid[-1]['end'],
              nonflat=int((y!=0).sum()),down=int((y<0).sum()),zero_rmse=float(np.sqrt((y*y).mean())),
              latest_date=allh[-1]['day'],models={},paired={})
        p={name:np.array([float(r[name]) for r in valid]) for name in TARGETS}
        joined=np.column_stack([fund_metrics(y,p[k]) for k in TARGETS])
        for length in ([20,10,40] if h==5 else [20]):
            values=boot(joined,idx,len(calendar),length).reshape(B+1,len(TARGETS),8)
            z={k:derived(values[:,i,:]) for i,k in enumerate(TARGETS)}
            if length==20:
                for k,v in z.items():
                    model=dict(metrics={key:interval(x) for key,x in v.items()},
                         correct=int((y*p[k]>0).sum()),latest=float(allh[-1][k]),
                         first_half=point(y[:n//2],p[k][:n//2]),second_half=point(y[n//2:],p[k][n//2:]),
                         delayed=point(late,p[k][:-1]),nonoverlap=[point(y[i::h],p[k][i::h]) for i in range(h)])
                    s['models'][k]=model
                    if k=='lag':family[f'{h}_lag_corr']=v['corr']
            comp={}
            for a,b in FUND_PAIRS:
                diff={key:z[a][key]-z[b][key] for key in ['corr','rmse_pp','accuracy','mse_pp2']}
                comp[a+'_minus_'+b]={key:interval(x) for key,x in diff.items()}
                if length==20 and a=='lag' and b in ['prior','qlib','now']:
                    for k in ['corr','mse_pp2']:family[f'{h}_{a}-{b}_{k}']=diff[k]
            s['paired'][str(length)]=comp
        result[str(h)]=s
        print('fund',h,[(key,round(s['models'][key]['metrics']['corr'][0],3)) for key in TARGETS])
    result['simultaneous']=simultaneous(family)
    save('fund_scores.json',result)

def load_stocks(h):
    with np.load(P/f'stocks_{h}.npz') as f:table={k:f[k] for k in f.files}
    with np.load(P/f'extras_{h}.npz') as f:table.update({k:f[k] for k in f.files})
    assert list(table['codes'])==EQUITIES
    return table

def quintile(scores,y,k):
    """Equal weights, splitting the last eligible place over exact score ties."""
    q=np.sort(scores,axis=1)[:,-k:-k+1] if k>1 else scores.max(1,keepdims=True)
    better=scores>q
    tied=scores==q
    frac=(k-better.sum(1,keepdims=True))/tied.sum(1,keepdims=True)
    return ((better+frac*tied)*y).sum(1)/k

def ranking(scores,y):
    m=scores.shape[1]
    a=rankdata(scores,axis=1)-(m+1)/2
    b=rankdata(y,axis=1)-(m+1)/2
    ic=(a*b).sum(1)/np.sqrt((a*a).sum(1)*(b*b).sum(1))
    top=quintile(scores,y,m//5)
    bottom=quintile(-scores,y,m//5)
    return np.column_stack((ic,(top-bottom)*100,(top-y.mean(1))*100,top*100))

def observed(mat,names,mask):
    return {k:dict(zip(['ic','spread_bp','excess_bp','top_bp'],mat[mask,i].mean(0).tolist())) for i,k in enumerate(names)}

def stocks():
    results={}
    family={}
    keys=['ic','spread_bp','excess_bp','top_bp']
    groups={'all':slice(0,30),'A':slice(0,10),'B':slice(10,20),'C':slice(20,30)}
    for h in HORIZONS:
        tab=load_stocks(h)
        d=tab['dates']
        start=int(np.searchsorted(d,OOS))
        available=np.isfinite(np.stack([tab[k] for k in STOCKS])).all((0,2))
        assert not available[:start].any()
        out={}
        date_rows=[]
        for target in ['actual','delayed']+(['next_intra'] if h==1 else []):
            valid=np.flatnonzero(available&np.isfinite(tab[target]).all(1))
            labels=tab[target][valid]
            per={}
            for g,sl in groups.items():
                if g!='all' and (target!='actual' or h!=5):continue
                metrics=np.stack([ranking(tab[k][valid,sl],labels[:,sl]) for k in STOCKS],axis=1)
                assert np.isfinite(metrics).all()
                m=dict(n=len(valid),first=d[valid[0]],last=d[valid[-1]],
                       point=observed(metrics,STOCKS,slice(None)))
                early=d[valid+h+(target=='delayed')]<'20240101'
                hold=d[valid]>='20240101'
                for name,mask in [('early',early),('holdout',hold)]:
                    m[name]={'n':int(mask.sum()),**observed(metrics,STOCKS,mask)}
                if target=='actual':
                    for ix,t in enumerate(valid):
                        date_rows.append(dict(date=d[t],end=d[t+h],fit=d[tab['fit'][t]],group=g,
                            **{k+'_'+key:metrics[ix,j,l] for j,k in enumerate(STOCKS) for l,key in enumerate(keys[:3])}))
                    m['lag_nonoverlap_ic']=[float(metrics[valid%h==o,0,0].mean()) for o in range(h)]
                    data=metrics.reshape(len(valid),-1)
                    for block in ([20,10,40] if g=='all' and h==5 else [20]):
                        draws=boot(data,valid-start,len(d)-start,block).reshape(B+1,len(STOCKS),4)
                        z={k:draws[:,i] for i,k in enumerate(STOCKS)}
                        comp={a+'_minus_'+b:{key:interval((z[a]-z[b])[:,j]) for j,key in enumerate(keys[:3])}
                                   for a,b in STOCK_PAIRS}
                        m['differences_'+str(block)]=comp
                        if block!=20:continue
                        m['intervals']={k:{key:interval(v[:,j]) for j,key in enumerate(keys)} for k,v in z.items()}
                        if g=='all':
                            family[f'{h}_lag_ic']=z['lag'][:,0]
                            for k in ['qlib','prior','now','own','roc5','rev20','mom12_1','alpha101']:
                                family[f'{h}_lag-{k}_ic']=z['lag'][:,0]-z[k][:,0]
                per[g]=m
            out[target]=per
        results[str(h)]=out
        write(f'stock_metrics_{h}.csv',date_rows)
        print('stock',h,out['actual']['all']['n'],out['actual']['all']['intervals']['lag'])
    results['simultaneous']=simultaneous(family)
    save('stock_scores.json',results)

if __name__=='__main__':
    fund()
    stocks()
