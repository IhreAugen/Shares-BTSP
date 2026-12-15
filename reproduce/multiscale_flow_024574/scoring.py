"""Shared eligibility, paired moving-block inference, and separate multiple-testing families."""
from common import P, np, B, block_means, save, write, OOS
from assemble import OLD
from moments import HS, SOURCES, BENCH, SORTS, LEVELS, EXTRA
from restricted import DIAG
from evaluate import ranking, fund_metrics, derived
import csv,json

FKEYS=['corr','rmse_pp','accuracy','mse_pp2','skill_zero']
SKEYS=['ic','spread_bp','excess_bp','top_bp']
FSTART='20260317'
FAMILIES={}
ESTIMATES=[]
EFFECTS=[]
DETAIL=[]
REPRO={}
BASEPAIRS=[('mix4',k) for k in ['lag','prior','qlib','buckets','linear','mix3','no_flow','rv']+SORTS]+[
    ('mix3','linear'),('linear','rv'),('rv','prior'),('rv','qlib'),('linear','prior'),('linear','qlib'),
    ('prior_enriched','prior'),('mix4','mix4_home'),('linear','linear_home'),('rv','rv_home'),
    ('mix3','mix3_home'),('df_matched','linear'),('df_matched','mix4'),('no_flow','rv')]

def load(sample,variant,h):
    base=f'{sample}_{variant}_{h}'
    with np.load(P/(base+'.npz')) as a:tab=dict(a)
    keys=BENCH.copy()
    if variant!='reference':keys+=LEVELS+EXTRA
    if variant=='strict' and (sample=='fund' or h==5):
        with np.load(P/(base+'_diagnostics.npz')) as a:tab.update(dict(a))
        keys+=DIAG
    if sample!='fund':keys+=SORTS
    if variant=='strict' and h==5 and sample!='external':
        # Same scoring dates, retaining all historical training information for price-only benchmarks.
        with np.load(P/f'{sample}_reference_{h}.npz') as old:
            for k in BENCH:
                tab['original_'+k]=old[k]
                keys.append('original_'+k)
    return tab,keys

def eligible(tab,keys,h,target='actual'):
    d=tab['date']
    shift=1 if target=='next_intra' else h+(target=='delayed')
    cut=int(np.searchsorted(d,OLD))
    ok=(tab['fit']>=0)&(np.arange(len(d))+shift<=cut)&np.isfinite(tab[target]).all(1)
    for k in keys:
        if k.startswith('original_'):
            assert np.isfinite(tab[k][ok]).all()
        else:ok&=np.isfinite(tab[k]).all(1)
    assert np.isfinite(tab['state'][ok]).all()
    return np.flatnonzero(ok)

def table(tab,keys,t,fund,target='actual',sl=slice(None)):
    y=tab[target][t,sl]
    if fund:
        return np.stack([fund_metrics(y[:,0],tab[k][t,0]) for k in keys],axis=1)
    m=np.stack([ranking(tab[k][t,sl],y) for k in keys],axis=1)
    assert np.isfinite(m).all()
    return m

def convert(mat,keys,fund):
    # Input (observed + draws, model, raw feature). Exclude undefined bootstrap correlations.
    with np.errstate(invalid='ignore',divide='ignore'):
        if not fund:return {k:dict(zip(SKEYS,mat[:,i,:].T)) for i,k in enumerate(keys)}
        out={}
        for i,k in enumerate(keys):
            z=mat[:,i,:]
            metrics=derived(z)
            near=((z[:,2]-z[:,0]**2)<1e-14)|((z[:,3]-z[:,1]**2)<1e-14)
            metrics['corr'][near]=np.nan
            out[k]=metrics
        return out

def resample(mat,idx,n,length,keys,fund):
    # Counts are bundled into the same calendar as all statistics. Gaps stay in place.
    x=np.zeros((n,1+mat.shape[1]*mat.shape[2]))
    x[idx,0]=1
    x[idx,1:]=mat.reshape(len(idx),-1)
    v=np.vstack((x.mean(0),block_means(x,length)))
    with np.errstate(invalid='ignore',divide='ignore'):
        a=v[:,1:]/v[:,:1]
    return convert(a.reshape(B+1,len(keys),-1),keys,fund)

def band(draw):
    z=draw[1:]
    z=z[np.isfinite(z)]
    assert abs(draw[0])<1e8 and len(z)>.9*B
    lo,hi=np.quantile(z,[.025,.975])
    return dict(estimate=draw[0],low=lo,high=hi,valid_draws=len(z))

def subtract(a,b):
    return {key:{q:v-b[key][q] for q,v in fields.items()} for key,fields in a.items()}

def collect(meta,z,sample,keys,fund):
    main=meta['variant']=='strict' and meta['block']==20
    reg=meta['regime']
    h=meta['h']
    quality='corr' if fund else 'ic'
    other='mse_pp2' if fund else 'spread_bp'
    def register(label,col,value):
        # Aggregate across all horizons jointly. Shock and secondary diagnostics form distinct families.
        if not main:return
        if reg=='all':
            group='primary' if label in ['mix4','mix4-lag','mix4-prior','mix4-qlib','mix4-linear',
                'mix4-mix3','mix4-no_flow','mix4-buckets']+['mix4-'+k for k in SORTS] else 'diagnostic'
        elif h==5 and reg in ('shock','shock_minus_calm'):
            group='regime'
        else:return
        family=FAMILIES.setdefault((sample,group),{})
        family[f'{h}|{reg}|{label}|{col}']=value
    for k in keys:
        for q,v in z[k].items():
            ESTIMATES.append(dict(**meta,model=k,metric=q,**band(v)))
            if k in ('mix4','rv','linear','mix3','no_flow','prior_enriched') and q==quality:
                register(k,q,v)
            if k=='mix4' and q in ('skill_zero','spread_bp'):register(k,q,v)
    for a,b in BASEPAIRS+[('mix4','original_'+k) for k in BENCH]:
        if a not in z or b not in z:continue
        for q in z[a]:
            if q in ('top_bp','skill_zero'):continue
            delta=z[a][q]-z[b][q]
            EFFECTS.append(dict(**meta,model=a,control=b,metric=q,**band(delta)))
            if q in [quality,other]:register(a+'-'+b,q,delta)

def ancillary(tag,tab,keys,t,mat,variant,h,sample,sl='all'):
    if len(t)<3:return
    fund=sample=='fund'
    z=convert(mat.mean(0,keepdims=True),keys,fund)
    d=tab['date']
    for k in keys:
        info=dict(sample=sample,variant=variant,h=h,subset=tag,group=sl,n=len(t),first=d[t[0]],last=d[t[-1]],
                  model=k,corr='',rmse_pp='',accuracy='',mse_pp2='',skill_zero='',ic='',spread_bp='',excess_bp='',
                  top_bp='',correct='',nonflat='',actual_down='',zero_rmse='')
        info.update({q:v[0] for q,v in z[k].items()})
        if fund:
            y=tab['delayed' if tag.startswith('delayed') else 'actual'][t,0]
            info.update(correct=int((y*tab[k][t,0]>0).sum()),nonflat=int((y!=0).sum()),
                      actual_down=int((y<0).sum()),zero_rmse=np.sqrt((y*y).mean()))
        DETAIL.append(info)

def verify_reference(sample,h,t,mat,keys):
    prev=json.loads((P/(sample+'_scores.json')).read_text())[str(h)]
    fund=sample=='fund'
    if not fund:prev=prev['actual']['all']
    assert len(t)==prev['n']
    z=convert(mat.mean(0,keepdims=True),keys,fund)
    err=[]
    for k in keys:
        for metric,x in z[k].items():
            old=prev['models'][k]['metrics'][metric][0] if fund else prev['point'][k][metric]
            err.append(abs(float(x[0]-old)))
    assert max(err)<1e-9
    REPRO[f'{sample}_{h}']=dict(n=len(t),compared=len(err),max_abs_error=max(err))

def evaluate(sample,variant,h):
    tab,keys=load(sample,variant,h)
    fund=sample=='fund'
    d=tab['date']
    t=eligible(tab,keys,h)
    cal0=int(np.searchsorted(d,FSTART if fund else OOS))
    count=int(np.searchsorted(d,OLD))-cal0
    assert min(t)>=cal0 and max(t)<cal0+count
    mat=table(tab,keys,t,fund)
    shock=tab['state'][t]==1
    sets={'all':np.ones(len(t),bool),'shock':shock,'calm':~shock}
    if fund and h==5:
        sets['own_shock']=tab['ownstate'][t,0]==1
        sets['own_calm']=tab['ownstate'][t,0]==0
    if variant=='reference':verify_reference(sample,h,t,mat,keys)
    for label,ok in sets.items():
        ancillary(label,tab,keys,t[ok],mat[ok],variant,h,sample)
    if variant=='strict':
        subsets=({'first_half':np.arange(len(t))<len(t)//2,'second_half':np.arange(len(t))>=len(t)//2}
           if fund else {'early':d[t+h]<'20240101','late':d[t]>='20240101'})
        for q in range(h):subsets['phase_'+str(q)]=t%h==q
        if h==5:
            from assemble import read_panel, MARKET
            from common import daily
            _,p=read_panel()
            r=daily(p[MARKET])
            subsets['shock_up']=shock&(r[t]>0)
            subsets['shock_down']=shock&(r[t]<0)
            for tag0,take in list(subsets.items()):
                if tag0 in ('early','late','first_half','second_half'):subsets['shock_'+tag0]=take&shock
        for label,ok in subsets.items():ancillary(label,tab,keys,t[ok],mat[ok],variant,h,sample)
        for target in ['delayed']+(['next_intra'] if not fund and h==1 else []):
            ix=eligible(tab,keys,h,target)
            val=table(tab,keys,ix,fund,target)
            ancillary(target,tab,keys,ix,val,variant,h,sample)
            ok=tab['state'][ix]==1
            ancillary(target+'_shock',tab,keys,ix[ok],val[ok],variant,h,sample)
        if sample=='stock' and h==5:
            for j,g in enumerate('ABC'):
                m=table(tab,keys,t,False,sl=slice(10*j,10*(j+1)))
                for reg in ['all','shock','calm']:
                    ok=sets[reg]
                    ancillary(reg,tab,keys,t[ok],m[ok],variant,h,sample,g)
        if not fund:
            # One row per date retains cross-sectional dependence when auditing stock inference.
            out=[]
            for i,day in enumerate(t):
                out.append(dict(day=d[day],end=d[day+h],fit=d[tab['fit'][day]],state=int(shock[i]),
                   **{key+'_'+q:mat[i,j,m] for j,key in enumerate(keys) for m,q in enumerate(SKEYS[:3])}))
            write(f'rank_{sample}_{h}.csv',out)
    for length in ([20,10,40] if variant=='strict' and h==5 else [20]):
        pair={}
        for reg,ok in sets.items():
            if reg.startswith('own') and length!=20:continue
            z=resample(mat[ok],t[ok]-cal0,count,length,keys,fund)
            pair[reg]=z
            meta=dict(sample=sample,variant=variant,h=h,block=length,regime=reg,n=int(ok.sum()),
                      first=d[t[ok][0]],last=d[t[ok][-1]],end=d[t[ok][-1]+h])
            collect(meta,z,sample,keys,fund)
        if variant=='strict':
            meta.update(regime='shock_minus_calm',n=len(t),first=d[t[0]],last=d[t[-1]],end=d[t[-1]+h])
            collect(meta,subtract(pair['shock'],pair['calm']),sample,keys,fund)
    print('scored',sample,variant,h,len(t),int(shock.sum()),flush=True)

def adjusted():
    result=[]
    for (sample,group),tests in FAMILIES.items():
        z=np.column_stack(list(tests.values()))
        valid=np.isfinite(z[1:]).all(1)
        draws=z[1:][valid]
        assert len(draws)>.9*B
        se=draws.std(0,ddof=1)
        assert (se>0).all()
        peak=(abs(draws-z[0])/se).max(1)
        q=np.quantile(peak,.95,method='higher')
        for key,x,s in zip(tests,z[0],se):
            h,regime,label,metric=key.split('|')
            result.append(dict(sample=sample,family=group,n_tests=len(tests),draws=len(draws),critical=q,h=h,
                regime=regime,label=label,metric=metric,estimate=x,low=x-q*s,high=x+q*s,
                adjusted_p=(1+(peak>=abs(x/s)).sum())/(len(peak)+1)))
    write('simultaneous.csv',result)

def run():
    for sample in SOURCES:
        for variant in ['reference','strict','partial','same_day']:
            if sample=='external' and variant=='reference':continue
            for h in HS if variant in ('reference','strict') and sample!='external' else [5]:
                evaluate(sample,variant,h)
    adjusted()
    write('model_metrics.csv',ESTIMATES)
    write('paired_effects.csv',EFFECTS)
    write('subsamples.csv',DETAIL)
    save('control_replication.json',REPRO)
    print('largest score disagreement vs archived control',max(r['max_abs_error'] for r in REPRO.values()))

if __name__=='__main__':run()
