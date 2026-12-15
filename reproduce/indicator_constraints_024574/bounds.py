"""Joint moment ranges, continuum upper certificates and exact discrete witnesses."""
import csv
import itertools
import json
import sys
import warnings
from fractions import Fraction as F
from pathlib import Path

P=Path(__file__).resolve().parent
sys.path[:0]=[str(P.parent/'joint_bootstrap_024574'),str(P.parent/'joint_tail_024574')]
from six_bootstrap import weights, features, np
import joint_tail as jt
from verify import nonnegative
import cvxpy as cp
import sympy as sp
from scipy.optimize import linprog

T=sp.Symbol('x')


def row(x):
    h=max(x-1,F(0))
    y=min(1,4*max(x-F(3,2),0)**2)
    return [1,x,x*x,x**3,x**4,h,h*h,h*h-h/2,y]


def sample_features(x):
    f=features(x)
    h=f[...,4]
    return np.concatenate((f,(h*h-h/2)[...,None],np.minimum(1,4*np.maximum(x-1.5,0)**2)[...,None]),axis=-1)


def ranges(f, w, count):
    f=f[:,:count]
    center=f.mean(0)
    delta=w@f-center
    scale=delta.std(0,ddof=1)
    active=scale>32*np.finfo(float).eps*np.max(abs(f),axis=0)
    scale[~active]=0
    z=np.divide(delta,scale,out=np.zeros_like(delta),where=active)
    q=float(np.quantile(np.abs(z).max(1),.95,method='higher'))
    lo,hi=center-q*scale,center+q*scale
    nonneg=[i for i in (1,3,4,5,7) if i<count]
    lo[nonneg]=np.maximum(0,lo[nonneg])
    if count==8:
        hi[7]=min(1,hi[7])
    return lo,hi,q


def rational_bounds(f,w,n):
    lo,hi,q=ranges(f,w,n)
    b=jt.old.outward_box(np.column_stack((lo,hi)))
    for j in (1,3,4,5,7):
        if j<n: b[j]=(max(0,b[j][0]),b[j][1] if j!=7 else min(1,b[j][1]))
    return b,q


def branch(c,i):
    # The four intervals meet at 1, 1.5 and 2. The event is closed at 2.
    g=c[7] if len(c)>7 else F(0)
    p=jt.branch([*c[:5],c[5]-g/2,c[6]+g],i>=1)
    y=c[8] if len(c)>8 else 0
    if i==2:
        p[0]+=9*y; p[1]-=12*y; p[2]+=4*y
    if i==3: p[0]+=y
    return p


def objective(c,bounds):
    return c[0]+sum(max(v*l,v*h) for v,(l,h) in zip(c[1:],bounds))


def global_majorant(c):
    for i,(a,b) in enumerate([(None,1),(1,sp.Rational(3,2)),(sp.Rational(3,2),2),(2,None)]):
        coeff=branch(c,i)
        coeff[0]-=int(i==3)
        poly=sp.Poly.from_list([sp.Rational(x) for x in reversed(coeff)],T,domain=sp.QQ)
        if not nonnegative(poly,a,b): return False
    return True


def upper_certificate(bounds):
    n=len(bounds)
    z=cp.Variable(n+1)
    c=list(z[i] for i in range(n+1))
    constraints=[]
    for i,(origin,step) in enumerate([(1,-1),(1,.5),(1.5,.5),(2,1)]):
        shift=jt.old.shifted_coefficients(branch(c,i),origin,step)
        shift[0]-=int(i==3)
        rep,psd=jt.interval_sos() if i in (1,2) else jt.old.sos_coefficients(2)
        constraints+=psd+[a==b for a,b in zip(shift,rep)]
    l,h=np.asarray(bounds,dtype=float).T
    prob=cp.Problem(cp.Minimize(z[0]+(h+l)/2@z[1:]+(h-l)/2@cp.abs(z[1:])),constraints)
    zero=[F(0)]*(n+1)
    options=[]
    for j in [0,6]+([8] if n==8 else []):
        coeff=zero.copy();coeff[j]=F(1)
        options.append((f'unit_feature_{j}',coeff,F(0)))
    logs=[]
    for solver in ('CLARABEL','SCS'):
        try:
            with warnings.catch_warnings(record=True) as messages:
                warnings.simplefilter('always')
                value=jt.old.solve(prob,solver)
            logs.append(dict(solver=solver,status=prob.status,objective=value,warnings=[str(x.message) for x in messages]))
            raw=[F(str(round(float(v),13))) for v in z.value]
            for eps in [F(0)]+[F(10)**k for k in range(-13,0)]:
                c=raw.copy();c[0]+=eps;c[4]+=eps
                if global_majorant(c):
                    options.append(('piecewise_SOS',c,eps))
                    break
            else: raise ValueError('Could not repair the dual candidate')
            break
        except Exception as exc:
            logs.append(dict(solver=solver,error=repr(exc)))
    name,c,eps=min(options,key=lambda op:objective(op[1],bounds))
    assert global_majorant(c)
    return dict(majorant=name,coefficients=list(map(str,c)),epsilon=str(eps),
                upper_exact=str(objective(c,bounds)),solver=logs)


def reconstruct(atoms, estimate, bounds):
    cols=[row(a)[:len(bounds)+1] for a in atoms]
    near=[(j+1,ep) for j,p in enumerate(estimate) for ep in bounds[j] if abs(float(ep)-p)<1e-7]
    for chosen in itertools.combinations(near,len(atoms)-1):
        eq=[(0,F(1)),*chosen]
        a=sp.Matrix([[v[j] for v in cols] for j,_ in eq])
        if a.det()==0: continue
        w=[F(x) for x in a.inv()*sp.Matrix([b for _,b in eq])]
        if min(w)<0: continue
        m=[sum(mass*v for mass,v in zip(w,r)) for r in zip(*cols)]
        if m[0]==1 and all(lo<=v<=hi for v,(lo,hi) in zip(m[1:],bounds)):
            return w
    raise ValueError('Could not reconstruct an exact feasible LP basis')


def lower_witness(sample,bounds,upper):
    n=len(bounds);step=F(1,100)
    grid=set(sample)|{j*step for j in range(-600,601)}
    best=sample,[F(1,len(sample))]*len(sample)
    best_p=sum(w for x,w in zip(*best) if x>=2)
    logs=[]
    lo,hi=np.asarray(bounds,dtype=float).T
    scale=np.maximum(np.maximum(abs(lo),abs(hi)),.001)
    for _ in range(4):
        nodes=sorted(grid)
        a=np.asarray([row(x)[1:n+1] for x in nodes],dtype=float).T
        matrix=a/scale[:,None]
        lp=linprog(-np.array([float(x>=2) for x in nodes]),A_ub=np.vstack((matrix,-matrix)),b_ub=np.r_[hi/scale,-lo/scale],
                   A_eq=np.ones((1,len(nodes))),b_eq=[1.],bounds=(0,None),method='highs-ds',
                   options={'primal_feasibility_tolerance':1e-10,'dual_feasibility_tolerance':1e-10})
        log=dict(mesh=str(step),status=lp.message);logs.append(log)
        if not lp.success: break
        atoms=[nodes[i] for i in np.flatnonzero(lp.x>1e-11)]
        try:
            w=reconstruct(atoms,a@lp.x,bounds)
            rate=sum((v for x,v in zip(atoms,w) if x>=2),F(0))
            if rate>=best_p: best_p,best=rate,(atoms,w)
        except ValueError as exc:
            log['reconstruction_error']=str(exc)
        if upper-best_p<F(1,10**8): break
        step/=10
        grid.update(x+j*step for x in atoms for j in range(-15,16))
    assert best_p<=upper
    return dict(lower_exact=str(best_p),nodes=list(map(str,best[0])),weights=list(map(str,best[1])),rounds=logs)


def run():
    with (P/'daily.csv').open() as src:
        sample=[-100*F(r['fund_return']) for r in csv.DictReader(src) if '2026-09-07'<r['day']<='2026-11-23']
    f=sample_features(np.asarray(sample,dtype=float));w=weights()
    boxes={n:rational_bounds(f,w,n) for n in (6,7,8)}
    frozen=json.loads((P.parent/'joint_bootstrap_024574'/'ranges.json').read_text())['2026-11-23']['configs'][0]
    assert boxes[6][0]==[tuple(map(F,x)) for x in frozen['ranges']]
    b6,b7,b8=[boxes[i][0] for i in (6,7,8)]
    cases={'original_six':b6,'original_plus_direction':b6+b7[6:],
           'joint7_projected_six':b7[:6],'joint7_direction':b7,
           'joint8_projected_seven':b8[:7],'joint8_all':b8,
           'original_plus_direction_and_score':b6+b7[6:]+b8[7:]}
    out={}
    for name,band in cases.items():
        upper=upper_certificate(band)
        witness=lower_witness(sample,band,F(upper['upper_exact']))
        out[name]=dict(bands=[[str(l),str(h)] for l,h in band],upper=upper,witness=witness)
        (P/'certificates.json').write_text(json.dumps(out,indent=2))
        print(name,100*float(F(witness['lower_exact'])),100*float(F(upper['upper_exact'])),flush=True)
    out2=dict(critical={str(n):q for n,(_,q) in boxes.items()},n=len(sample),
              centers=f.mean(0).tolist(),score_positive=int(sum(f[:,7]>0)),max_loss=float(max(sample)),
              bounded_score_betting_upper=1-float(np.exp((np.log(.05)+np.log1p(-f[:,7]).sum())/len(sample))),
              zero_event_iid_cp=1-.05**(1/len(sample)))
    (P/'focal.json').write_text(json.dumps(out2,indent=2))


if __name__=='__main__':
    run()
