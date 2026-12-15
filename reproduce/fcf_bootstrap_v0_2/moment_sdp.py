"""Independent univariate half-line SDP and exact certificates on R.

All coefficients and moments of returned certificates are rational. Solvers
propose candidates; exact rational root counts certify polynomial inequalities.
The real-line support intentionally matches v0.1 (not the physical return support).
"""
from fractions import Fraction as F
import math
import cvxpy as cp
import numpy as np
import sympy as sp

T = sp.Symbol('t')


def frac(x):
    return x if isinstance(x,F) else F(str(x))


def outward_float(x, direction):
    """Float enclosing a rational in the stated direction (toward +/- infinity)."""
    v=float(x); exact=F.from_float(v)
    if (direction>0 and exact<x) or (direction<0 and exact>x):
        v=math.nextafter(v,math.inf if direction>0 else -math.inf)
    return v


def outward_box(a):
    """Enclose the floating statistical box exactly on a 1e-12 rational grid."""
    den = 10**12
    return [(F(math.floor(float(lo)*den)-1,den), F(math.ceil(float(hi)*den)+1,den)) for lo,hi in a]


def matrix(y, n):
    return cp.bmat([[y[i+j] for j in range(n)] for i in range(n)])


def localizer(y, c, d, sign):
    return cp.bmat([[sign*(y[i+j+1]-c*y[i+j]) for j in range(d)] for i in range(d)])


def solve(prob, solver='CLARABEL'):
    options = dict(tol_gap_abs=1e-10,tol_gap_rel=1e-10,tol_feas=1e-10,max_iter=300) if solver=='CLARABEL' else dict(eps=1e-8,max_iters=150000)
    prob.solve(solver=solver,verbose=False,**options)
    if prob.status not in ('optimal','optimal_inaccurate'):
        raise RuntimeError(f'{solver}: {prob.status}')
    return float(prob.value)


def primal(d,c,side,m=None,box=None,projection=False,solver='CLARABEL'):
    """Split moment relaxation on closed half-lines. side=-1 means x<=c; +1 x>=c.

    projection=True for d=1 adds an unsplit degree-4 moment PSD constraint
    and the full four-dimensional box, a numerical check of the shared feasible projection.
    """
    c=float(c)
    L,R=cp.Variable(2*d+1),cp.Variable(2*d+1)
    total=L+R
    constraints=[matrix(L,d+1)>>0,matrix(R,d+1)>>0,localizer(L,c,d,-1)>>0,localizer(R,c,d,1)>>0,total[0]==1]
    if m is not None:
        constraints += [total==np.array(list(map(float,m[:2*d+1])))]
    else:
        lo,hi=np.array([[float(z) for z in b] for b in box]).T
        if projection and d==1:
            m4=cp.Variable(5)
            constraints += [m4[:3]==total, matrix(m4,3)>>0,m4[1:]>=lo,m4[1:]<=hi]
        else:
            constraints += [total[1:]>=lo[:2*d],total[1:]<=hi[:2*d]]
    prob=cp.Problem(cp.Maximize(L[0] if side==-1 else R[0]),constraints)
    value=solve(prob,solver)
    lv,rv=L.value,R.value
    def eig(z):
        a=np.array([[z[i+j] for j in range(d+1)] for i in range(d+1)])
        return float(np.linalg.eigvalsh(a).min())
    def loc(z,s):
        a=np.array([[s*(z[i+j+1]-c*z[i+j]) for j in range(d)] for i in range(d)])
        return float(np.linalg.eigvalsh(a).min())
    tv=lv+rv
    if m is not None: residual=float(np.max(np.abs(tv-np.array(list(map(float,m[:2*d+1]))))))
    else: residual=max(abs(tv[0]-1),float(np.max(lo[:2*d]-tv[1:])),float(np.max(tv[1:]-hi[:2*d])),0)
    return {'value':value,'status':prob.status,'min_eigenvalue':min(eig(lv),eig(rv),loc(lv,-1),loc(rv,1)), 'moment_residual':residual}


def shifted_coefficients(p,c,sign):
    d=len(p)-1
    return [sum(p[j]*math.comb(j,k)*c**(j-k)*sign**k for j in range(k,d+1)) for k in range(d+1)]


def sos_coefficients(d):
    """SOS on [0,infty): z_d^T Q z_d + t*z_(d-1)^T S z_(d-1)."""
    Q,S=cp.Variable((d+1,d+1),symmetric=True),cp.Variable((d,d),symmetric=True)
    coef=[]
    for k in range(2*d+1):
        a=sum(Q[i,j] for i in range(d+1) for j in range(d+1) if i+j==k)
        b=sum(S[i,j] for i in range(d) for j in range(d) if i+j==k-1)
        coef.append(a+b)
    return coef,[Q>>0,S>>0]


def candidate(d,c,side,m=None,box=None,solver='CLARABEL'):
    """Solve explicitly for a dual majorant, independently from split moments."""
    p=cp.Variable(2*d+1); c=float(c)
    constraints=[]
    for sign in (-1,1):
        coef,psd=sos_coefficients(d)
        u=shifted_coefficients([p[k] for k in range(2*d+1)],c,sign)
        constraints += psd+[u[k]-(int(sign==side) if k==0 else 0)==coef[k] for k in range(2*d+1)]
    if m is not None:
        objective=p @ np.array(list(map(float,m[:2*d+1])))
    else:
        lo,hi=np.array([[float(z) for z in b] for b in box[:2*d]]).T
        objective=p[0]+((lo+hi)/2)@p[1:]+((hi-lo)/2)@cp.abs(p[1:])
    prob=cp.Problem(cp.Minimize(objective),constraints)
    v=solve(prob,solver)
    return p.value, v, prob.status


def nonnegative_halfline(coeff):
    """Exact test: strip t factors; sign near 0 positive; no odd positive real root.

    SymPy calls exact Sturm root counting over QQ. Endpoints/zeros are allowed.
    """
    coeff=[frac(v) for v in coeff]
    while coeff and coeff[-1]==0: coeff.pop()
    if not coeff: return True
    while coeff[0]==0: coeff.pop(0)
    if coeff[0] < 0: return False
    poly=sp.Poly.from_list([sp.Rational(v.numerator,v.denominator) for v in coeff[::-1]],gens=T,domain=sp.QQ)
    _,factors=poly.sqf_list()
    return all(mult%2==0 or factor.count_roots(0, sp.oo)==0 for factor,mult in factors)


def is_majorant(p,c,side):
    for sign in (-1,1):
        a=shifted_coefficients(p,frac(c),sign)
        a[0] -= int(sign==side)
        if not nonnegative_halfline(a): return False
    return True


def rational_certificate(p,c,side,m=None,box=None):
    """Repair candidate by adding epsilon*(1+x^(2d)), then verify exactly.

    The verified objective is an exact rational number; no PSD tolerance or grid is used.
    """
    raw=[F(str(round(float(v),13))) for v in p]
    for eps in [F(0)]+[F(10)**k for k in range(-13,1)]:
        q=raw.copy(); q[0]+=eps; q[-1]+=eps
        if is_majorant(q,c,side):
            if m is not None: obj=sum(a*b for a,b in zip(q,m))
            else: obj=q[0]+sum(max(a*lo,a*hi) for a,(lo,hi) in zip(q[1:],box))
            upper=min(F(1),obj)
            return {'coeff_rational':list(map(str,q)),'repair_epsilon':str(eps),'objective_float':float(obj),
                    'objective_exact':str(obj),'certified_upper_exact':str(upper),'certified_upper':outward_float(upper,1),'exact_nonnegative':True}
    # The constant 1 is always a valid fallback; label explicitly.
    q=[F(1)]+[F(0)]*(len(raw)-1)
    assert is_majorant(q,c,side)
    return {'coeff_rational':list(map(str,q)),'repair_epsilon':'fallback','objective_float':1.,'objective_exact':'1','certified_upper_exact':'1','certified_upper':1.,'exact_nonnegative':True}


def singular_fixed(m,c):
    """Exact forced finite-support measure from a null Hankel polynomial, if singular.

    m is known to come from a probability measure. Return None for nonsingular.
    """
    d=(len(m)-1)//2
    a=[sp.Rational(v.numerator,v.denominator) for v in m]
    H=sp.Matrix(d+1,d+1,lambda i,j:a[i+j]); ns=H.nullspace()
    if not ns: return None
    poly=sp.Poly(sum(ns[0][i]*T**i for i in range(d+1)),T)
    roots=sp.real_roots(poly)
    roots=list(dict.fromkeys(roots)); n=len(roots)
    if not n: raise ValueError('No real support for supplied singular moments')
    weights=sp.Matrix(n,n,lambda i,j:roots[j]**i).inv()*sp.Matrix(a[:n])
    if not all(w>=0 for w in weights):raise ValueError('Singular moments force a negative atomic weight')
    if not all(sp.simplify(sum(w*r**k for w,r in zip(weights,roots))-a[k])==0 for k in range(len(a))):
        raise ValueError('Singular moments are not consistent with the forced support')
    c=sp.Rational(c.numerator,c.denominator)
    closed=sum(w for w,r in zip(weights,roots) if r<=c); opened=sum(w for w,r in zip(weights,roots) if r<c)
    return {'closed_le':float(closed),'open_lt':float(opened),'mass_at_threshold':float(closed-opened),
            'support':list(map(str,roots)),'weights':list(map(str,weights))}
