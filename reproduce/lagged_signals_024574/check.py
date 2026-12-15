"""Independent projection, signal timing and rank checks. No forecasting routines imported."""
import csv
import json
from fractions import Fraction as F
from common import P, np, read, save, STOCKS, SECTORS, MARKET, OOS, block_means, SEED


def records(name):
    with (P/name).open() as fp:return list(csv.DictReader(fp))


def output(name):
    return json.loads((P/name).read_text())


def signals(level):
    # Explicit 21-date windows instead of the fitted model's aligned arrays.
    x=np.full((len(level),5*level.shape[1]),np.nan)
    for t in range(20,len(level)):
        block=level[t-20:t+1]
        if not np.isfinite(block).all():continue
        r=np.diff(block,axis=0)/block[:-1]*100
        x[t]=np.stack([r[-1],100*(block[-1]-block[-6])/block[-6],
              100*(block[-1]-block[0])/block[0],np.linalg.norm(r,axis=0)/np.sqrt(20),
              np.clip(-1-r[-1],0,None)],axis=1).ravel()
    return x


def fit_augmented(x,y,current):
    mx=x.mean(0)
    sd=np.sqrt(np.mean((x-mx)**2,axis=0))
    sd[sd<1e-12]=1.
    z=(x-mx)/sd
    aug=np.vstack((z,np.sqrt(len(z))*np.eye(z.shape[1])))
    rhs=np.vstack((y-y.mean(0),np.zeros((z.shape[1],y.shape[1]))))
    coef=np.linalg.lstsq(aug,rhs,rcond=None)[0]
    return y.mean(0)+(current-mx)/sd@coef


def check_fits(dates,prices,label,codes):
    fund=label=='fund'
    table=records(label+'_forecasts.csv')
    level=np.column_stack([prices[k] for k in codes])
    f=signals(level)
    index={d:i for i,d in enumerate(dates)}
    target=level[:,:1] if fund else level
    step=126 if fund else 252
    delta=0
    fits=0
    for h in (1,5):
        r=100*(target[h:]-target[:-h])/target[:-h]
        valid=np.isfinite(f[:-h]).all(1)
        for j in range(h+1):valid&=np.isfinite(target[j:len(target)-h+j]).all(1)
        rows=[v for v in table if v['h']==str(h)]
        for i,row in enumerate(rows):
            t=index[row['signal_date' if fund else 'signal']]
            anchor=index[row['fit_date' if fund else 'fit']]
            latest=index[row['last_label']]
            assert latest<=anchor<=t and t-anchor<5
            known=np.flatnonzero(valid[:anchor-h+1])[-step:]
            assert len(known)==step and known[-1]+h==latest
            assert dates[known[0]]==row['train_start' if fund else 'first_train']
            if t+h<len(dates):
                assert dates[t+h]==row['target_end' if fund else 'end']
                if valid[t]:
                    truth=[float(row['realized_pp'])] if fund else [float(row['ret_'+k]) for k in codes]
                    assert np.max(np.abs(np.array(truth)-r[t]))<1e-10
            if not fund and i%97!=0 and i!=len(rows)-1:continue
            # All fund predictions and a systematic sample of each stock/sector panel.
            pred=fit_augmented(f[known],r[known],f[t])
            expected=[float(row['all'])] if fund else [float(row['all_'+k]) for k in codes]
            delta=max(delta,float(np.max(abs(pred-expected))))
            fits+=1
    assert delta<1e-9
    return dict(forecast_dates_checked=len(table),independent_fits=fits,max_error_pp=delta)


def check_correlations(dates,prices,label,codes):
    panel=np.column_stack([prices[k] for k in codes+[MARKET]])
    ret=np.diff(panel,axis=0)/panel[:-1]
    use=(dates[1:-1]>=OOS)&np.isfinite(ret[:-1]).all(1)&np.isfinite(ret[1:]).all(1)
    now,later=ret[:-1][use],ret[1:][use]
    delta=0.
    for row in records('lead_lag.csv'):
        if row['group']!=label:continue
        i,j=codes.index(row['source']),codes.index(row['target'])
        controls=np.column_stack((np.ones(len(now)),now[:,j],now[:,-1]))
        data=np.column_stack((now[:,i],later[:,j]))
        resid=data-controls@np.linalg.lstsq(controls,data,rcond=None)[0]
        delta=max(delta,abs(float(row['test'])-np.corrcoef(resid.T)[0,1]))
        assert float(row['simultaneous_low'])<=0<=float(row['simultaneous_high'])
    for row in records('same_day.csv'):
        if row['group']!=label:continue
        i,j=codes.index(row['left']),codes.index(row['right'])
        delta=max(delta,abs(float(row['same_day'])-np.corrcoef(now[:,i],now[:,j])[0,1]))
    assert delta<1e-10
    return float(delta)


def cross_section(name,group,codes,score,expected,h):
    values=[]
    for r in records(name):
        if r.get('h','5')!=str(h) or not r['ret_'+codes[0]]:continue
        x=np.array([float(r[score+'_'+k]) for k in codes])
        y=np.array([float(r['ret_'+k]) for k in codes])
        def ranks(a):
            return np.array([sum(a<b)+.5*sum(a==b) for b in a])
        values.append(np.corrcoef(ranks(x),ranks(y))[0,1])
    err=abs(np.mean(values)-expected)
    assert err<1e-12,(group,score,err)
    return len(values)


def run():
    dates,prices=read()
    results={}
    for name,codes in [('fund',['024574','159221',*SECTORS]),('stocks',STOCKS),('sectors',SECTORS)]:
        results[name]=check_fits(dates,prices,name,codes)
        if name!='fund':
            results[name]['link_replay_max_diff']=check_correlations(dates,prices,name,codes)
            for h in [1,5]:
                ref=output('selection.json')[name][str(h)+'_close']
                for score in ('own','all'):
                    n=cross_section(name+'_forecasts.csv',name,codes,score,ref['estimates'][score+'_ic'][0],h)
                    assert n==ref['n']
    extra=sum(output('replication_design.json')['pairs'],[])
    for group,codes in [('stocks',STOCKS),('replication',extra)]:
        ref=output('replication.json')[group]['immediate']
        for score,key in [('gap','gap_ic'),('own','own_shock_ic')]:
            n=cross_section(group+'_gap.csv',group,codes,score,ref['estimates'][key][0],5)
            assert n==ref['n']
    # Directly compound fractional NAV returns for every completed fund horizon.
    nav=records('raw/daily.csv')
    returns={r['day'].replace('-',''):F(r['fund_return']) for r in nav}
    calendar=list(returns)
    for r in records('fund_forecasts.csv'):
        if not r['target_end']:continue
        start=calendar.index(r['signal_date'])+1
        gross=F(1)
        for day in calendar[start:start+int(r['h'])]:gross*=1+returns[day]
        assert abs(float((gross-1)*100)-float(r['realized_pp']))<1e-10
    for n,length in [(173,5),(1439,20)]:
        values=np.arange(n*3,dtype=float).reshape(n,3)/n
        starts=np.random.default_rng(SEED).integers(n,size=(11,(n+length-1)//length))
        idx=((starts[:,:,None]+np.arange(length))%n).reshape(11,-1)[:,:n]
        delta=abs(block_means(values,length)[:11]-values[idx].mean(1))
        assert delta.max()<1e-11
    results['fund_labels_exact_input_replay']=True
    results['paired_bootstrap_direct_draws_checked']=22
    save('checks.json',results)
    print(results)


if __name__=='__main__':run()
