"""Which sector inputs help the 5-day price/volatility baseline? Diagnostics on all 173 dates."""
from common import P,np,save,write,block_means
from assemble import read_panel,MARKET,SECTORS,OLD
from verify_solve import z,dual,primitives
from scoring import FSTART,eligible,table,resample,band
from supplement_scores import get_tab
from evaluate import simultaneous
import csv

def run():
    d,p=read_panel()
    tab,old=get_tab('fund','units',5)
    t=eligible(tab,old,5)
    names=['home','plus_strength','plus_volatility','rv','linear','lag','prior','qlib',
           'market_reversal','fund_reversal1','fund_reversal5']
    for k in names:
        if k not in tab:tab[k]=np.full_like(tab['actual'],np.nan)
    R=p[MARKET]
    for k,level,h in [('market_reversal',R,1),('fund_reversal1',p['024574'],1),('fund_reversal5',p['024574'],5)]:
        tab[k][t,0]=100*(1-level[t]/level[t-h])
    with (P/'fund_units_5_clock.csv').open() as fp:clocks=list(csv.DictReader(fp))
    for r in clocks:
        ix=np.array([int(x) for x in r['train_indices'].split()])
        y=tab['actual'][ix,0]
        test=np.searchsorted(d,r['signals'].split('|'))
        n=len(ix)
        s,v,_=primitives(p,['024574','159221']+SECTORS+[MARKET],np.r_[ix,test],np.ones(len(d)))
        home=np.column_stack((s[:,[0,1,-1]].reshape(len(s),-1),v[:,[0,1,-1]].reshape(len(v),-1)))
        strength=s[:,2:-1].reshape(len(s),-1)
        risk=v[:,2:-1].reshape(len(v),-1)
        for key,blocks in [('home',[home]),('plus_strength',[home,strength]),('plus_volatility',[home,risk]),
                           ('rv',[home,strength,risk])]:
            x=z(np.column_stack(blocks),n)
            forecast=dual(x,y,n)
            if key=='rv':assert np.max(abs(forecast-tab[key][test,0]))<1e-9
            else:tab[key][test,0]=forecast
    fact=table(tab,names,t,True)
    start=np.searchsorted(d,FSTART)
    n=np.searchsorted(d,OLD)-start
    event=tab['state'][t]==1
    tests={}
    records=[]
    effects=[]
    comparisons=[('rv',v) for v in ['home','plus_strength','plus_volatility','market_reversal',
                   'fund_reversal1','fund_reversal5','qlib','prior']]+[
                   ('plus_strength','home'),('plus_volatility','home'),('linear','rv')]
    for reg,ok in [('all',np.ones(len(t),bool)),('shock',event),('calm',~event)]:
        out=resample(fact[ok],t[ok]-start,n,20,names,True)
        for k,e in out.items():
            y=tab['actual'][t[ok],0]
            x=tab[k][t[ok],0]
            records.append(dict(model=k,regime=reg,n=len(y),correct=int((x*y>0).sum()),corr=e['corr'][0],
                                rmse=e['rmse_pp'][0],accuracy=e['accuracy'][0]))
        for a,b in comparisons:
            for q in ['corr','accuracy','mse_pp2']:
                value=out[a][q]-out[b][q]
                tests[reg+'|'+a+'|'+b+'|'+q]=value
    active={k:v for k,v in tests.items() if v[1:].std()>1e-12}
    sim=simultaneous(active)
    for key,v in tests.items():
        g,a,b,q=key.split('|')
        result=sim['estimates'].get(key,['','','',''])
        effects.append(dict(regime=g,model=a,control=b,metric=q,**band(v),
                    sim_lo=result[1],sim_hi=result[2],adjusted_p=result[3]))
    write('sector_inputs.csv',records)
    write('sector_increment.csv',effects)
    write('simple_fund_signals.csv',[dict(day=d[i],end=d[i+5],shock=tab['state'][i],actual=tab['actual'][i,0],
                      **{k:tab[k][i,0] for k in names}) for i in t])
    print('industry controls',len(t),len(tests),len(active))
if __name__=='__main__':run()
