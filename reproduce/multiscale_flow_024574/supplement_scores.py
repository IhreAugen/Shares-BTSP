"""Secondary specifications scored separately. Keep the primary comparisons unchanged."""
from scoring import (P,np,OLD,HS,SOURCES,B,load,eligible,table,convert,resample,band,write,save,
                     FSTART,OOS,FKEYS,SKEYS,block_means)
from evaluate import simultaneous
import csv

COMPARISONS=[('fourth',k) for k in ['mix4','mix3','linear','rv','lag','prior','qlib','mom12_1']]+[
    ('rank_linear','linear'),('rank_mix3','mix3'),('rank_mix4','mix4'),('rank_fourth','fourth'),
    ('rank_mix4','linear'),('rank_fourth','linear'),('rank_linear','rv'),('linear','rv'),
    ('linear','qlib'),('linear','lag'),('linear','prior'),('rv','qlib'),('rv','prior'),('rv','lag'),
    ('mix4','linear'),('mix4','qlib'),('mix4','lag'),('mix4','prior'),('no_flow','rv'),
    ('shares_linear','linear'),('shares_linear','rv'),('both_linear','shares_linear'),('both_linear','linear'),
    ('shares_mix4','mix4'),('both_mix4','mix4'),('shares_fourth','fourth'),('both_fourth','fourth')]
POINT=[]
METRICS=[]
PAIRED=[]
MULTI={}
OUTLIERS=[]

def get_tab(name,tag,h):
    tab,methods=load(name,tag,h)
    base=f'{name}_{tag}_{h}'
    for suffix in ['lift']+(['rank'] if h==5 else []):
        with np.load(P/f'{base}_{suffix}.npz') as aux:
            assert not set(aux.files)&set(tab)
            tab.update(dict(aux))
            methods+=list(aux.files)
    return tab,methods

def panel(tab,methods,name,tag,h,label,days,mat,boot_lengths,target='actual'):
    fund=name=='fund'
    d=tab['date']
    start=int(np.searchsorted(d,FSTART if fund else OOS))
    count=int(np.searchsorted(d,OLD))-start
    info=dict(sample=name,variant=tag,h=h,subset=label,n=len(days),first=d[days[0]],last=d[days[-1]])
    z=convert(mat.mean(0,keepdims=True),methods,fund)
    if fund:
        y=tab[target][days,0]
        down=(y<0).astype(float)
        nonflat=(y!=0).astype(float)
    for k in methods:
        a=dict(**info,model=k,**{q:'' for q in FKEYS+SKEYS+['correct','nonflat','down','zero_rmse','mae','max_abs_pred']})
        a.update({q:v[0] for q,v in z[k].items()})
        if fund:
            x=tab[k][days,0]
            a.update(correct=int((y*x>0).sum()),nonflat=int(nonflat.sum()),down=int(down.sum()),
                zero_rmse=float(np.sqrt((y*y).mean())),mae=float(abs(x-y).mean()),max_abs_pred=float(abs(x).max()))
            if h==5 and label=='all':
                err=(x-y)**2
                j=int(np.argmax(err))
                OUTLIERS.append(dict(variant=tag,model=k,day=d[days[j]],last_flow=d[days[j]-1],
                    model_prediction=x[j],actual=y[j],max_loss_share=err[j]/err.sum(),flow=tab['flow_latest'][days[j],0],
                    corr_without_worst=float(np.corrcoef(np.delete(x,j),np.delete(y,j))[0,1]),
                    rmse_without_worst=np.sqrt(np.delete(err,j).mean())))
        POINT.append(a)
    for length in boot_lengths:
        zall=resample(mat,days-start,count,length,methods,fund)
        primary='corr' if fund else 'ic'
        family=MULTI.setdefault(name,{})
        if fund:
            w=np.zeros((count,2))
            w[days-start]=np.column_stack((down,nonflat))
            w=np.vstack((w.mean(0),block_means(w,length)))
            # Some calendar draws contain no origins in a selected half. Leave undefined, report counts.
            downrate=np.divide(w[:,0],w[:,1],where=w[:,1]>0,out=np.full(len(w),np.nan))
        for k in methods:
            for metric,x in zall[k].items():
                METRICS.append(dict(**info,block=length,model=k,metric=metric,**band(x)))
                if label=='all' and length==20 and k in ['linear','rv','mix4','fourth','rank_mix4','rank_linear','rank_fourth'] and metric==primary:
                    family[f'{tag}|{h}|{k}|{metric}']=x
            if fund:
                PAIRED.append(dict(**info,block=length,model=k,control='always_down',metric='accuracy',
                             **band(zall[k]['accuracy']-downrate)))
        for a,b in COMPARISONS:
            if a not in methods or b not in methods:continue
            for q in ([primary,'mse_pp2','rmse_pp','accuracy'] if fund else [primary,'spread_bp','excess_bp']):
                delta=zall[a][q]-zall[b][q]
                PAIRED.append(dict(**info,block=length,model=a,control=b,metric=q,**band(delta)))
                if label=='all' and length==20 and q in (primary,'mse_pp2','spread_bp'):
                    family[f'{tag}|{h}|{a}-{b}|{q}']=delta

def evaluate(name,tag,h):
    tab,methods=get_tab(name,tag,h)
    t=eligible(tab,methods,h)
    isfund=name=='fund'
    d=tab['date']
    vals=table(tab,methods,t,isfund)
    flag=tab['state'][t]==1
    masks=dict(all=np.ones(len(t),bool),shock=flag,calm=~flag)
    if h==5:
        if isfund:
            masks.update(first_half=np.arange(len(t))<len(t)//2,second_half=np.arange(len(t))>=len(t)//2)
            if tag=='units':
                st,st_keys=load('fund','strict',5)
                strict_t=eligible(st,st_keys,5)
                joint=np.isin(t,strict_t)
                assert joint.sum()==len(strict_t)
                masks.update(common_signals=joint,excluded_signals=~joint)
        else:masks.update(early=d[t+h]<'20240101',late=d[t]>='20240101')
        masks.update({'phase_'+str(j):t%h==j for j in range(h)})
        t1=eligible(tab,methods,h,'delayed')
        panel(tab,methods,name,tag,h,'delayed',t1,table(tab,methods,t1,isfund,'delayed'),[],'delayed')
    for label,m in masks.items():
        runs=[]
        if label=='all':runs=[20,10,40] if h==5 and tag=='units' else [20]
        elif h==5 and label in ('shock','calm','first_half','second_half','common_signals'):runs=[20]
        panel(tab,methods,name,tag,h,label,t[m],vals[m],runs)
    if isfund:
        rows=[]
        for i in np.flatnonzero(tab['fit']>=0):
            rows.append(dict(day=d[i],end=d[i+h] if i+h<len(d) else '',scored=int(i in t),fit=d[tab['fit'][i]],
             flow_end=d[i-1],shock=tab['state'][i],actual=tab['actual'][i,0] if np.isfinite(tab['actual'][i,0]) else '',
             **{q:tab[q][i,0] for q in methods}))
        write(f'fund_{tag}_{h}_predictions.csv',rows)
    print('additional',name,tag,h,len(t),len(methods),flush=True)

def run():
    for name in SOURCES:
        for h in HS if name=='fund' else [5]:
            evaluate(name,'strict',h)
            if name=='fund':evaluate(name,'units',h)
    records=[]
    for sample,family in MULTI.items():
        sim=simultaneous(family)
        for key,(value,lo,hi,adj) in sim['estimates'].items():
            tag,h,label,metric=key.split('|')
            records.append(dict(sample=sample,variant=tag,h=h,label=label,metric=metric,estimate=value,
                        low=lo,high=hi,adjusted_p=adj,critical=sim['critical'],tests=len(family)))
    write('supplement_simultaneous.csv',records)
    write('supplement_points.csv',POINT)
    write('supplement_metrics.csv',METRICS)
    write('supplement_effects.csv',PAIRED)
    write('fund_influence.csv',OUTLIERS)

if __name__=='__main__':run()
