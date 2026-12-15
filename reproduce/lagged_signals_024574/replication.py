"""Repeat the fixed tracking-residual test on other names over the same market dates."""
import csv
import gzip
import hashlib
import json
from common import np, P, STOCKS, OOS, read, daily, mean_intervals, save, write
from prepare import stock_table
from forecast import walk, rank_measures


def second_sample(dates):
    pairs=json.loads((P/'replication_design.json').read_text())['pairs']
    codes=[c for pair in pairs for c in pair]
    assert len(set(codes))==10 and not (set(codes)&set(STOCKS))
    manifest={r['tag']:r for r in map(json.loads,(P/'manifest.jsonl').read_text().splitlines())}
    levels={}
    quality={}
    for code in codes:
        data=gzip.decompress((P/'raw'/(code+'.json.gz')).read_bytes())
        assert hashlib.sha256(data).hexdigest()==manifest[code]['sha256']
        prices,quality[code]=stock_table(json.loads(data)['data'],code,dates)
        levels[code]=np.array([prices.get(d,np.nan) for d in dates])
    return codes,levels,quality


def assess(dates,codes,px,label):
    level=np.column_stack([px[c] for c in codes])
    ret=daily(level)
    _,y,est,meta=walk(dates,level,5,False)
    scores={name:np.full_like(y,np.nan) for name in ('gap','own_shock')}
    scores.update(own=est['own'],all=est['all'])
    peers=[]
    records=[]
    last=None
    for t,(origin,train) in meta.items():
        if last!=origin:
            returns=ret[train]
            mu=returns.mean(0)
            vol=returns.std(0)
            standardized=(returns-mu)/vol
            corr=standardized.T@standardized/len(returns)
            picks=np.argmax(corr-2*np.eye(len(codes)),axis=1)
            rho=corr[np.arange(len(codes)),picks]
            last=origin
        own=-((ret[t-4:t+1]-mu)/vol).sum(0)/np.sqrt(5)
        gap=(own-rho*own[picks])/np.sqrt(1-rho**2)
        scores['own_shock'][t]=own
        scores['gap'][t]=gap
        peers.append(picks)
        records.append(dict(date=dates[t],fit=dates[origin],last_label=dates[train[-1]+5],
                     end=dates[t+5] if t+5<len(dates) else '',
                     **{'match_'+code:codes[picks[j]] for j,code in enumerate(codes)},
                     **{'gap_'+c:k for c,k in zip(codes,gap)},**{'own_'+c:k for c,k in zip(codes,own)},
                     **{'ret_'+c:(k if np.isfinite(k) else '') for c,k in zip(codes,y[t])}))
    write(label+'_gap.csv',records)
    out=dict(same_business=float(np.mean(np.asarray(peers)==(np.arange(10)^1))))
    if label=='stocks':
        with (P/'stocks_peer_scores.csv').open() as file:
            old={r['date']:r for r in csv.DictReader(file) if r['h']=='5'}
        error=max(abs(float(old[r['date']]['reversal_'+c])-r['gap_'+c]) for r in records for c in codes)
        assert error<1e-10
        out['independent_formula_max_delta']=error
    dates0=np.searchsorted(dates,OOS)
    for lag in (0,1):
        actual=np.full_like(y,np.nan)
        actual[:len(actual)-lag]=y[lag:]
        mask=np.isfinite(scores['gap']+actual).all(1)
        stats={}
        for key,pred in scores.items():
            ic,spread,excess=rank_measures(pred[mask],actual[mask])
            stats[key+'_ic']=ic
            stats[key+'_spread_bp']=100*spread
            stats[key+'_top_vs_equal_bp']=100*excess
        for key in ['ic','spread_bp','top_vs_equal_bp']:
            stats['gain_'+key]=stats['gap_'+key]-stats['own_shock_'+key]
        values=np.full((len(dates),len(stats)),np.nan)
        values[mask]=np.column_stack(list(stats.values()))
        intervals=mean_intervals(values[dates0:],20)
        section=dict(n=int(mask.sum()),estimates={k:r.tolist() for k,r in zip(stats,intervals)})
        for early,name in [(True,'2021_2023'),(False,'2024_2026')]:
            sub=(dates[mask]<'20240101')==early
            section[name]={k:float(z[sub].mean()) for k,z in stats.items() if k in
                           ('gap_ic','gain_ic','gap_spread_bp','gap_top_vs_equal_bp')}
        out['immediate' if lag==0 else 'one_close_later']=section
    return out


if __name__=='__main__':
    dates,px=read()
    extra,more,quality=second_sample(dates)
    result=dict(stocks=assess(dates,STOCKS,px,'stocks'),replication=assess(dates,extra,more,'replication'),
                replication_sources=quality)
    save('replication.json',result)
    for key in ['stocks','replication']:
        m=result[key]['immediate']
        print(key,m['n'],result[key]['same_business'])
        print({k:v for k,v in m['estimates'].items() if k in
              ('gap_ic','own_shock_ic','gain_ic','gap_spread_bp','gap_top_vs_equal_bp','all_ic','own_ic')})
