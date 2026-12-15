"""Synchronized resampling of two NAV return streams and the fitted tracking equation."""
import csv
import hashlib
import json
import sys
from fractions import Fraction as F
from pathlib import Path

P=Path(__file__).resolve().parent
PREV=P.parent/'indicator_constraints_024574'
sys.path[:0]=[str(P.parent/'joint_bootstrap_024574'),str(PREV),str(P.parent/'joint_tail_024574')]
from six_bootstrap import weights, features, np, N, B, SEED, BLOCK

SEVEN=['loss','loss2','loss3','loss4','H','H2','G']
NAMES=(['fund_'+s for s in SEVEN]+['U','U2','V','V2','UV','a','b','v']
       +['etf_'+s for s in SEVEN])
NONNEG=[1,3,4,5,8,10,14,16,18,19,20]


def save(name,obj):
    (P/name).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')


def read_pairs():
    with (PREV/'daily.csv').open() as src:
        rows=list(csv.DictReader(src))
    dates=np.array([r['day'] for r in rows])
    assert len(dates)==327 and np.all(dates[1:]>dates[:-1]) and dates[-1]=='2026-12-10'
    losses=[]
    for key in ('fund','etf'):
        values=[-100*F(r[key+'_return']) for r in rows]
        for j in range(1,len(rows)):
            yesterday=F(rows[j-1][key+'_nav'])
            today=F(rows[j][key+'_nav'])+F(rows[j][key+'_cash'])
            assert values[j]==100*(1-today/yesterday)
        losses.append(np.asarray(values,dtype=float))
    return dates,*losses


def seven(x):
    f=features(x)
    return np.column_stack((f,f[:,5]-.5*f[:,4]))


def raw(x,t):
    u=-100*np.log1p(-x/100)
    v=-100*np.log1p(-t/100)
    return np.column_stack((seven(x),u,u*u,v,v*v,u*v,seven(t)))


def project(m,gap=None):
    """Project U-V on V, then add one to the slope. Use raw moments for analytic laws."""
    mv,vv=m[...,9:11].T
    if gap is None:
        mu,uu,uv=m[..., [7,8,11]].T
        md,dd,dv=mu-mv,uu+vv-2*uv,uv-vv
    else:
        md,dd,dv=gap.T
    cov=dv-md*mv
    var_v=vv-mv**2
    if np.any(var_v<=1e-14):
        raise ValueError('Degenerate ETF variance in a projection')
    correction=cov/var_v
    slope=1+correction
    intercept=md-correction*mv
    noise_var=dd-md**2-correction*cov
    if np.min(noise_var)<-1e-12:
        raise ValueError('Negative residual variance')
    fit=np.stack((intercept,slope,np.maximum(noise_var,0)),axis=-1)
    return np.concatenate((m[...,:12],fit,m[...,12:]),axis=-1)


def gap_features(f):
    d=f[:,7]-f[:,9]
    return np.column_stack((d,d*d,d*f[:,9]))


def estimated(f):
    return project(f.mean(0),gap_features(f).mean(0))


def box(f,w):
    gap=gap_features(f)
    center=project(f.mean(0),gap.mean(0))
    draws=project(w@f,w@gap)
    dev=draws-center
    sd=dev.std(0,ddof=1)
    active=sd>32*np.finfo(float).eps*np.max(np.abs(draws),axis=0)
    sd[~active]=0
    z=np.abs(np.divide(dev,sd,out=np.zeros_like(dev),where=active))
    def endpoints(n):
        q=float(np.quantile(z[:,:n].max(axis=1),.95,method='higher'))
        lo=center[:n]-q*sd[:n]
        hi=center[:n]+q*sd[:n]
        for j in NONNEG:
            if j<n: lo[j]=max(0,lo[j])
        return q,np.column_stack((lo,hi))
    q,band=endpoints(22)
    q7,old=endpoints(7)
    return center,sd,q,band,q7,old


def envelope(band):
    """Outward grid, shared by the numerical relaxation and rational verification."""
    grid=10**12
    out=np.column_stack((np.floor(band[:,0]*grid)-1,np.ceil(band[:,1]*grid)+1))/grid
    for i in NONNEG:
        if i<len(out): out[i,0]=max(0,out[i,0])
    return out


def in_box(target,band):
    return (target>=band[:,0])&(target<=band[:,1])


def selected(dates,f,w,day):
    end=list(dates).index(day)+1
    history=f[end-N:end]
    center,sd,q,band,q7,old=box(history,w)
    fixed=band.copy()
    fixed[:7]=old
    u,v=history[:,7],history[:,9]
    noise=u-center[12]-center[13]*v
    gram=np.column_stack((np.ones(N),u,v,noise))
    gram=gram.T@gram/N
    assert max(abs(noise.mean()),abs(noise@v/N),abs(noise@noise/N-center[14]))<1e-12
    return dict(first=dates[end-N],last=day,n=N,q22=q,q7=q7,center=center.tolist(),sd=sd.tolist(),
                gram=gram.tolist(),joint=envelope(band).tolist(),fixed=envelope(fixed).tolist())


def run():
    dates,x,t=read_pairs()
    f=raw(x,t)
    w=weights()
    result=dict(names=NAMES,boot=dict(n=N,B=B,seed=SEED,block=BLOCK),
                daily_sha256=hashlib.sha256((PREV/'daily.csv').read_bytes()).hexdigest())
    for key,day in [('original','2026-11-23'),('latest',dates[-1])]:
        row=selected(dates,f,w,day)
        result[key]=row
        print(key,row['first'],row['last'],row['q7'],row['q22'],row['center'][12:15])
    frozen=json.loads((PREV/'certificates.json').read_text())['joint7_direction']['bands']
    assert np.max(np.abs(np.array([[float(F(z)) for z in pair] for pair in frozen])
                         -np.array(result['original']['fixed'][:7])))<2e-12
    save('ranges.json',result)


if __name__=='__main__':run()
