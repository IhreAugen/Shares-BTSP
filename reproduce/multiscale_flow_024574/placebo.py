"""How much of the apparent |partial correlation| is a small-sample effect?"""
import csv
from regimes import joint_rows, PERIODS, EDGES, LAGS, PANEL, read_panel, P, np, SEED, save, write

def partial(a,b):
    # Frisch-Waugh-Lovell on a common sample. First remove market and intercept.
    n=len(a)
    x=a[:,:-1].copy()
    y=b.reshape(n,-1).copy()
    m=a[:,-1]-a[:,-1].mean()
    for z in (x,y):
        z-=z.mean(0)
        z-=np.outer(m,(m@z)/(m@m))
    xx=x.T@x
    xy=(x.T@y).reshape(x.shape[1],len(LAGS),x.shape[1])
    yy=(y*y).sum(0).reshape(len(LAGS),-1)
    var=xx.diagonal()
    i,j=np.array(EDGES).T
    # Remove target's own current return from each cross product.
    num=xy[i,:,j]-xx[i,j,None]*xy[j,:,j]/var[j,None]
    va=var[i]-xx[i,j]**2/var[j]
    vb=yy[:,j].T-xy[j,:,j]**2/var[j,None]
    return num/np.sqrt(va[:,None]*vb)

def describe(r):
    return np.r_[np.median(abs(r)),np.median(abs(r.reshape(2,300,len(LAGS))),axis=1).ravel()]

def run():
    d,p=read_panel()
    cal,sel,a,b,state,gs=joint_rows(d,p,PERIODS[-1])
    hit=state[:,-1]==1
    calm=np.flatnonzero(~hit)
    n=int(hit.sum())
    observed=partial(a[hit],b[hit])
    ordinary=partial(a[calm],b[calm])
    with (P/'regime_edges.csv').open() as fp:
        raw=[r for r in csv.DictReader(fp) if r['shock_type']=='market']
    error=max(float(abs(arr.ravel()-np.array([float(r[key]) for r in raw])).max())
                for arr,key in [(observed,'rho_shock'),(ordinary,'rho_calm')])
    assert error<1e-9
    rng=np.random.default_rng(SEED)
    def stat(idx):return describe(partial(a[idx],b[idx]))
    equal=np.array([stat(rng.choice(calm,n,replace=False)) for _ in range(2000)])
    # A non-parametric reference preserving clustering in the ordered complete observations.
    # These rotations include both states and are descriptive, not p-values.
    rotated=np.array([stat(np.roll(hit,s)) for s in range(1,len(hit))])
    keys=['all']+[f'{side}_{h}' for side in ('sector_first','stock_first') for h in LAGS]
    result=[]
    for i,(k,v1,v0) in enumerate(zip(keys,describe(observed),describe(ordinary))):
        row=dict(key=k,shock=v1,calm=v0)
        for label,z in [('equal_n',equal),('rotated',rotated)]:
            lo,med,hi=np.quantile(z[:,i],[.025,.5,.975])
            row.update({label+'_lo':lo,label+'_median':med,label+'_hi':hi,
                         label+'_fraction_at_least_observed':np.mean(z[:,i]>=v1)})
        result.append(row)
    write('placebo_by_lag.csv',result)
    save('placebo_summary.json',dict(n_shock=n,n_calm=len(calm),reps=len(equal),rotations=len(rotated),
        independent_correlation_error=error,pooled=result[0],calibration='descriptive; dependent pairs and dates'))
    print(n,len(calm),error,result[0])

if __name__=='__main__':run()
