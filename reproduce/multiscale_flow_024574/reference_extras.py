"""Diagnostics specified after viewing primary results. Never replace primary predictions."""
from dataset import universe, np, matrix, EQUITIES, SECTORS, GROUPS, FUND, HORIZONS, LAGS
from common import P, write, daily
from projections import windows, lagged, single, standardize, stock_projection, inputs, ahead

def extra(x):
    original=inputs(x).reshape(len(x),x.shape[1],5)
    added=np.concatenate((original,lagged(x)[:,:,1:]),axis=-1)  # today already in original
    r=daily(x)
    blocks=[]
    for first,last in zip([0]+LAGS[:-1],LAGS):
        a=np.full_like(x,np.nan)
        w=last-first
        a[last-1:]=np.lib.stride_tricks.sliding_window_view(r[:len(r)-first],w,axis=0).mean(-1)
        blocks.append(a)
    return {'prior_plus':added,'buckets':np.stack(blocks,axis=-1)}

def run():
    dates,p,_=universe()
    records=[]
    for fund in (True,False):
        x=matrix(p,FUND if fund else EQUITIES+SECTORS)
        features=extra(x)
        for h in HORIZONS:
            y=ahead(x[:,:1] if fund else x[:,:len(EQUITIES)],h)
            more={k:np.full_like(y,np.nan) for k in features}
            for origin,train,test in windows(dates,x,y,h,fund):
                for k,v in features.items():
                    if fund:
                        more[k][test]=single(v.reshape(len(v),-1),y,train,test)
                    else:
                        z,obs=standardize(v,train,test)
                        more[k][test]=stock_projection(z,obs,y[train])
                if fund:
                    for t in test:records.append(dict(h=h,day=dates[t],**{k:v[t,0] for k,v in more.items()}))
            if not fund:np.savez_compressed(P/f'extras_{h}.npz',**more)
        if fund:write('fund_extra.csv',records)
        print('supplementary diagnostics',('fund' if fund else 'stocks'),flush=True)

if __name__=='__main__':run()
