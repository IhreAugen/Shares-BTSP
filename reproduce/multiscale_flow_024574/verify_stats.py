"""Literal ranking, event OLS, exact resampling checks and a finite four-way interaction fixture."""
from common import P,np,save,B,SEED,block_means
from assemble import read_panel,MARKET,SECTORS
from verify_clock import SETS
from itertools import product
from fractions import Fraction
import csv,json
from edges import resample_weights

def rows(file):
    with (P/file).open() as f:return list(csv.DictReader(f))

def percentile_checks(d):
    # Reference the raw index-list expansion, separately from count-based and cumulative-sum routines.
    worst=0.
    for period in ['20260317','20210101','20240101']:
        n=int(np.searchsorted(d,'20261210')-np.searchsorted(d,period))
        x=np.random.default_rng(720).normal(size=(n,3))
        for length in [10,20,40]:
            m=(n+length-1)//length
            starts=np.random.default_rng(SEED).integers(n,size=(B,m))
            w=resample_weights(np.ones(n,bool),length)
            stat=block_means(x,length)
            for j in [0,1,7,62,207,921,2260,B-1]:
                ids=np.concatenate([np.arange(s,s+length)%n for s in starts[j]])[:n]
                assert np.allclose(w[j]*n,np.bincount(ids,minlength=n),atol=1e-11,rtol=0)
                worst=max(worst,float(np.max(abs(stat[j]-x[ids].mean(0)))))
    assert worst<1e-11
    return worst

def spearman(x,y):
    # A midrank is half the difference between numbers less and greater, plus a constant.
    def rank(a):return np.sign(a[:,:,None]-a[:,None,:]).sum(-1)
    r,s=rank(x),rank(y)
    return (r*s).sum(1)/np.sqrt((r**2).sum(1)*(s**2).sum(1))

def top(x,y):
    k=x.shape[1]//5
    above=(x[:,None,:]>x[:,:,None]).sum(-1)
    equals=(x[:,:,None]==x[:,None,:]).sum(-1)
    w=np.minimum(np.maximum(k-above,0),equals)/equals
    assert np.max(abs(w.sum(1)-k))<1e-13
    return (w*y).sum(1)/k

def check_stock(d,sample):
    data=rows(f'rank_{sample}_5.csv')
    with np.load(P/f'{sample}_strict_5.npz') as a:tab=dict(a)
    t=np.searchsorted(d,[r['day'] for r in data])
    assert list(d[t+5])==[r['end'] for r in data]
    y=tab['actual'][t]
    worst=0.
    for k in ['mix4','linear','prior','lag','qlib','roc5','rev20','mom12_1','alpha101']:
        x=tab[k][t]
        tests={'ic':spearman(x,y),'spread_bp':100*(top(x,y)-top(-x,y)),'excess_bp':100*(top(x,y)-y.mean(1))}
        for name,v in tests.items():
            worst=max(worst,float(abs(v-np.array([float(r[k+'_'+name]) for r in data])).max()))
    assert worst<1e-10
    return dict(n=len(t),checks=len(t)*27,max_error=worst)

def direct_fund(d,tag):
    data=rows('fund_'+tag+'_5_predictions.csv')
    records=[r for r in data if r['scored']=='1']
    prior=rows('raw/daily.csv')
    returns={r['day'].replace('-',''):Fraction(r['fund_return']) for r in prior}
    positions=np.searchsorted(d,[r['day'] for r in records])
    exact=[]
    for i in positions:
        a=Fraction(1)
        for t in d[i+1:i+6]:a*=1+returns[t]
        exact.append(float((a-1)*100))
    y=np.array(exact)
    delta=float(np.max(abs(y-np.array([float(r['actual']) for r in records]))))
    assert delta<1e-10
    # Direct, full 4000-draw recomputation of one paired interval for each fund variant.
    k1,k2=('mix4','linear') if tag=='strict' else ('linear','rv')
    a=np.array([float(r[k1]) for r in records]);b=np.array([float(r[k2]) for r in records])
    start=np.searchsorted(d,'20260317')
    size=np.searchsorted(d,'20261210')-start
    lookup=np.full(size,-1)
    lookup[positions-start]=np.arange(len(positions))
    rng=np.random.default_rng(SEED)
    starts=rng.integers(size,size=(B,(size+19)//20))
    res=[]
    def corr(a,b):
        a=a-a.mean()
        b=b-b.mean()
        return a@b/np.sqrt((a@a)*(b@b))
    for s in starts:
        seq=lookup[((s[:,None]+np.arange(20))%size).ravel()[:size]]
        j=seq[seq!=-1]
        res.append(corr(y[j],a[j])-corr(y[j],b[j]))
    bounds=np.quantile(res,[.025,.975])
    row=next(r for r in rows('supplement_effects.csv') if
        (r['sample'],r['variant'],r['subset'],r['h'],r['block'],r['model'],r['control'],r['metric'])==
        ('fund',tag,'all','5','20',k1,k2,'corr'))
    diff=float(abs(bounds-np.array([float(row['low']),float(row['high'])])).max())
    assert diff<1e-10
    return dict(n=len(y),fraction_label_error_pp=delta,bootstrap_pair=k1+'-'+k2,bounds_error=diff,draws=B)

def reg_check(d,p):
    from regimes import joint_rows,PERIODS,PANEL,LAGS
    cal,sel,a,b,state,_=joint_rows(d,p,PERIODS[-1])
    latest=rows('regime_edges.csv')
    q={}
    worst=0.
    for r in latest:
        key=(r['source'],r['target'],r['shock_type'])
        if key not in q:
            i,j=PANEL.index(key[0]),PANEL.index(key[1])
            ind=state[:,i if key[2]=='source' else -1]
            beta=[]
            for g in (0,1):
                good=ind==g
                x=np.column_stack((a[good,i],np.ones(good.sum()),a[good,j],a[good,-1]))
                beta.append(np.linalg.lstsq(x,b[good,:,j],rcond=None)[0][0])
            q[key]=beta
        k=LAGS.index(int(r['lag']))
        u,v=q[key]
        worst=max(worst,abs(float(r['b_shock'])-v[k]),abs(float(r['delta'])-(v[k]-u[k])))
    assert worst<1e-10
    return dict(n=len(latest),max_error=worst)

def positive_control():
    from moments import build_blocks,gram_predict
    from fourth import project
    # Full factorial with mean-zero signed coordinates. All nonempty products are orthonormal.
    x=np.array(list(product([-1.,1.],repeat=3)))
    n=len(x)
    y=np.prod(x,axis=1)
    u=np.vstack((x,x))
    f=u[:,2:3]
    parts=build_blocks(u[:,0,None,None],u[:,1,None,None],f,n)
    a=np.column_stack(parts)
    assert np.allclose(a[:n].T@a[:n]/n,np.eye(7))
    out=gram_predict(a,y,n,dict(linear=3,mix3=6,mix4=7))
    exact,third,_=project(a[:,:6],f,y,n)
    assert max(abs(out['linear']).max(),abs(out['mix3']).max(),abs(third).max())<1e-12
    # Unit regularization halves the cubic regression coefficient. Restricted lift halves it again.
    assert np.max(abs(out['mix4']-.5*y))<1e-12 and np.max(abs(exact-.25*y))<1e-12
    return dict(n=n,linear_max=float(abs(out['linear']).max()),third_max=float(abs(out['mix3']).max()),
             cubic_first=float(out['mix4'][0]),fourth_gram_first=float(exact[0]))

def timing_check(d,p):
    from moments import features
    cases={}
    for sample in SETS:
        t=np.searchsorted(d,'20260511')
        original=features(d,p,sample,'strict')
        changed={}
        for key,x in p.items():
            changed[key]=x.copy()
            after=t if key.startswith('f_') else t+1
            changed[key][after:]*=-2.
        mutated=features(d,changed,sample,'strict')
        for k in ['s','v','flow','valid']:
            assert np.array_equal(original[k][:t+1],mutated[k][:t+1],equal_nan=True)
        for k in original['base']:
            assert np.array_equal(original['base'][k][:t+1],mutated['base'][k][:t+1],equal_nan=True)
        assert not np.array_equal(original['flow'][t+1:],mutated['flow'][t+1:],equal_nan=True)
        cases[sample]=d[t]
    return cases

if __name__=='__main__':
    d,p=read_panel()
    q=dict(circular_expansion=percentile_checks(d),fund={tag:direct_fund(d,tag) for tag in ['strict','units']},
           ranking={name:check_stock(d,name) for name in ['stock','external']},slopes=reg_check(d,p),
           synthetic=positive_control(),future_mutation=timing_check(d,p))
    save('statistics_check.json',q)
    print(q)
