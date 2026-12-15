"""Outer PSD relaxation and exact dual bounds for the paired moment problem."""
import json
import warnings
from fractions import Fraction as F

from panel import P, np, save
import cvxpy as cp
import joint_tail as jt
from bounds import objective


def split_marginal(stats, fund, con):
    """Order-four univariate moment and support matrices on each hinge/tail interval."""
    pieces=[cp.Variable(5) for _ in range(3 if fund else 2)]
    for j,y in enumerate(pieces):
        con.append(jt.old.matrix(y,3)>>0)
        if j==0:
            g=[y[i]-y[i+1] for i in range(3)]
        elif j==1 and fund:
            g=[3*y[i+1]-2*y[i]-y[i+2] for i in range(3)]
        else:
            g=[y[i+1]-j*y[i] for i in range(3)]
        con.append(jt.old.matrix(g,2)>>0)
    total=sum(pieces)
    right=sum(pieces[1:])
    con.extend([total[0]==1,total[1:]==stats[:4],stats[4]==right[1]-right[0],
                stats[5]==right[2]-2*right[1]+right[0],stats[6]==stats[5]-.5*stats[4]])
    return pieces[-1][0]


class PairedPSD:
    """McCormick envelopes keep coefficient uncertainty in a convex outer problem."""
    def __init__(self):
        m=cp.Variable(22)
        self.m=m
        self.lo,self.hi=cp.Parameter(22),cp.Parameter(22)
        scale=np.ones(22)
        scale[12]=100
        scale[14]=10000
        con=[cp.multiply(scale,m-self.lo)>=0,cp.multiply(scale,self.hi-m)>=0]
        tail=split_marginal(m[:7],True,con)
        split_marginal(m[15:],False,con)
        u,uu,v,vv,uv,a,b,q=[m[j] for j in range(7,15)]
        self.gram=cp.Variable((6,6),symmetric=True)
        # Basis (1, X, T, U, V, 100 N). Remaining cross moments are free.
        gram=self.gram
        con.extend([gram>>0,gram[0,:]==cp.hstack([1,m[0],m[15],u,v,0]),
                    gram[1,1]==m[1],gram[2,2]==m[16],gram[3,3]==uu,
                    gram[4,4]==vv,gram[3,4]==uv,gram[3,5]==100*q,
                    gram[4,5]==0,gram[5,5]==10000*q])
        for offset,log_mean,log_square,cross in [(0,u,uu,gram[1,3]),(15,v,vv,gram[2,4])]:
            x,x2,x3=[m[offset+i] for i in range(3)]
            # Sign of -log(1-y)-y-y^2/2 matches y. Cubic Taylor is a global minorant.
            con.extend([cross>=x2+x3/200,log_square>=x2+x3/100,
                        log_mean>=x+x2/200+x3/30000])
        self.products=[]
        def product(i,j):
            z=cp.Variable()
            xy=cp.Parameter(4)
            self.products.append((i,j,xy))
            li,lj,hi,hj=self.lo[i],self.lo[j],self.hi[i],self.hi[j]
            con.extend([z>=li*m[j]+lj*m[i]-xy[0],z>=hi*m[j]+hj*m[i]-xy[1],
                        z<=li*m[j]+hj*m[i]-xy[2],z<=hi*m[j]+lj*m[i]-xy[3]])
            return z
        # E N = E VN = 0, E UN = E N^2 = q. No assumption of independence.
        con.extend([u==a+product(13,9),uv==product(12,9)+product(13,10),
                    uu==product(12,7)+product(13,11)+q])
        self.problem=cp.Problem(cp.Maximize(tail),con)
        assert self.problem.is_dpp()

    def solve(self,band,details=False):
        self.lo.value,self.hi.value=band.T
        for i,j,p in self.products:
            l,h=band[i]
            r,s=band[j]
            p.value=[l*r,h*s,l*s,h*r]
        logs=[]
        for retry in (False,True):
            try:
                tol=2e-9 if not retry else 2e-8
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter('always')
                    val=self.problem.solve(solver='CLARABEL',warm_start=not retry,
                            tol_gap_abs=tol,tol_gap_rel=tol,tol_feas=tol,max_iter=160)
                status=self.problem.status
                logs.extend(str(w.message) for w in caught)
                if status not in ('optimal','optimal_inaccurate') or not np.isfinite(val):
                    raise ValueError(str(status))
                gram=np.linalg.eigvalsh(self.gram.value).min()
                z=self.m.value
                violation=max(0.,float(np.max(band[:,0]-z)),float(np.max(z-band[:,1])))
                out=dict(value=float(val),status=status,min_eigen=float(gram),max_band_violation=violation,logs=logs)
                if details:
                    out.update(relaxed_moments=z.tolist(),gram=self.gram.value.tolist(),
                               worst_constraint_residual=max(float(np.max(c.violation())) for c in self.problem.constraints))
                return out
            except (cp.error.SolverError,ValueError) as exc:
                logs.append(str(exc))
        return dict(value=None,status='failed',logs=logs)


def rational(band):
    return [(F(str(lo)),F(str(hi))) for lo,hi in band]


class Dual:
    """Piecewise quartic certificates. A nonnegative multiplier uses E[U^2]."""
    def __init__(self,log_link):
        self.link=log_link
        self.z=cp.Variable(8)
        self.lam=cp.Variable(nonneg=True)
        self.positive=cp.Parameter(7)
        self.width=cp.Parameter(7,nonneg=True)
        self.logcap=cp.Parameter(nonneg=True)
        con=[] if log_link else [self.lam==0]
        c=[self.z[i] for i in range(8)]
        raw=[*c[:5],c[5]-c[7]/2,c[6]+c[7]]
        raw[2]+=self.lam
        raw[3]+=self.lam/100
        for origin,sign,active,tail,compact in [(1,-1,False,0,False),(1,1,True,0,True),(2,1,True,1,False)]:
            shifted=jt.old.shifted_coefficients(jt.branch(raw,active),origin,sign)
            shifted[0]-=tail
            rep,psd=jt.interval_sos() if compact else jt.old.sos_coefficients(2)
            con+=psd+[x==y for x,y in zip(shifted,rep)]
        obj=self.z[0]+self.positive@self.z[1:]+self.width@cp.abs(self.z[1:])+self.lam*self.logcap
        self.problem=cp.Problem(cp.Minimize(obj),con)
        assert self.problem.is_dpp()

    def upper(self,band):
        l,h=band[:7].T
        self.positive.value=(l+h)/2
        self.width.value=(h-l)/2
        self.logcap.value=band[8,1] if self.link else 0
        bounds=rational(band[:7])
        cap=F(str(self.logcap.value))
        candidates=[]
        notes=[]
        for ind in (0,6):
            c=[F(0)]*8
            c[ind]=F(1)
            candidates.append((objective(c,bounds),c,F(0),F(0),'basic'))
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                jt.old.solve(self.problem,'CLARABEL')
            notes.extend(str(w.message) for w in caught)
            orig=[F(str(round(float(t),12))) for t in self.z.value]
            lam=max(F(0),F(str(round(float(self.lam.value),12)))) if self.link else F(0)
            for repair in [F(0)]+[F(10)**k for k in range(-12,-2)]:
                c=orig.copy()
                c[0]+=repair
                c[4]+=repair
                p=[*c[:5],c[5]-c[7]/2,c[6]+c[7]]
                p[2]+=lam
                p[3]+=lam/100
                if jt.certified_on_real_line(p):
                    candidates.append((objective(c,bounds)+lam*cap,c,lam,repair,'SOS'))
                    break
            else: notes.append('No exact repair of SOS candidate')
        except (cp.error.SolverError,ValueError,RuntimeError) as exc:
            notes.append(str(exc))
        cost,c,lam,repair,kind=min(candidates,key=lambda it:it[0])
        return dict(exact=str(cost),upper=jt.old.outward_float(cost,1),coefficients=list(map(str,c)),
                    multiplier=str(lam),repair=str(repair),kind=kind,logs=notes)


def run():
    ranges=json.loads((P/'ranges.json').read_text())
    psd=PairedPSD()
    plain=Dual(False)
    linked=Dual(True)
    out={}
    for name in ('original','latest'):
        out[name]={}
        for config in ('joint','fixed'):
            band=np.asarray(ranges[name][config])
            result=dict(fund=plain.upper(band),log_upper=linked.upper(band),relaxation=psd.solve(band,True))
            out[name][config]=result
            save('sdp.json',out)
            r=result['relaxation']
            print(name,config,'fund / PSD / certified',result['fund']['upper'],r['value'],result['log_upper']['upper'],
                  r['status'],r.get('worst_constraint_residual'),r['logs'])


if __name__=='__main__':run()
