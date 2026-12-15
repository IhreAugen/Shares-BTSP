"""Worst-case tail over *one distribution* satisfying all six bootstrap ranges."""
import argparse
import csv
import datetime as dt
import hashlib
import itertools
import json
import sys
import warnings
from fractions import Fraction as F

from six_bootstrap import (P, PRIOR, N, B, BLOCK, LEVEL, SEED, NAMES, NONNEG,
                           features, joint_box, load_daily, weights, np)
sys.path.insert(0,str(PRIOR))
import joint_tail as jt
import verify as independent
import cvxpy as cp
import sympy as sp
from scipy.optimize import linprog


def box_objective(c, bounds):
    return c[0]+sum(max(a*l,a*h) for a,(l,h) in zip(c[1:],bounds))


class RobustDual:
    def __init__(self):
        template = jt.JointDual()
        self.c = template.coeff
        self.mid = cp.Parameter(6)
        self.rad = cp.Parameter(6,nonneg=True)
        obj = self.c[0]+self.mid @ self.c[1:]+self.rad @ cp.abs(self.c[1:])
        self.prob = cp.Problem(cp.Minimize(obj),template.problem.constraints)

    def certificate(self, bounds):
        b = np.array(bounds,dtype=float)
        self.mid.value = b.mean(axis=1)
        self.rad.value = (b[:,1]-b[:,0])/2
        # 1, H, and H^2 each dominate the closed event X>=2 globally.
        choices = [('one',[F(1)]+[F(0)]*6),('hinge',[F(0)]*5+[F(1),F(0)]),
                   ('hinge_squared',[F(0)]*6+[F(1)])]
        messages = []
        log = {}
        for solver in ('CLARABEL','SCS'):
            try:
                with warnings.catch_warnings(record=True) as ws:
                    warnings.simplefilter('always')
                    val = jt.old.solve(self.prob,solver)
                log = {'solver':solver,'objective':val,'status':self.prob.status,
                       'warnings':[str(w.message) for w in ws]}
                raw = [F(str(round(float(x),13))) for x in self.c.value]
                for eps in [F(0)]+[F(10)**k for k in range(-13,0)]:
                    c = raw.copy()
                    c[0] += eps
                    c[4] += eps
                    if jt.certified_on_real_line(c):
                        choices.append(('six_moment_SOS',c))
                        log['epsilon']=str(eps)
                        break
                else:
                    raise ValueError('candidate could not be certified')
                break
            except Exception as exc:
                messages.append(f'{solver}: {exc!r}')
        name,c = min(choices,key=lambda z:box_objective(z[1],bounds))
        assert independent.verify_poly(c) and jt.certified_on_real_line(c)
        value = box_objective(c,bounds)
        return dict(type=name,coefficients=list(map(str,c)),upper_exact=str(value),
                    upper=jt.old.outward_float(value,1),numerical=log,errors=messages)


def feasible_witness(bounds,sample):
    """Grid is used only for a lower bound on the continuum supremum."""
    nodes = sorted(set(sample)|{F(i,100) for i in range(-500,501)})
    cols = np.array([jt.features(x)[1:] for x in nodes],dtype=float).T
    lo,hi = np.array(bounds,dtype=float).T
    res = linprog(-np.array([float(x>=2) for x in nodes]),A_eq=np.ones((1,len(nodes))),
                  b_eq=[1.],A_ub=np.vstack([cols,-cols]),b_ub=np.r_[hi,-lo],
                  method='highs-ds',options={'primal_feasibility_tolerance':1e-10,
                                             'dual_feasibility_tolerance':1e-10})
    if not res.success:
        raise ValueError(res.message)
    active = np.flatnonzero(res.x>1e-10)
    atoms = [nodes[i] for i in active]
    k = len(atoms)
    exact_cols = [jt.features(x) for x in atoms]
    active_ineq = []
    for j,v in enumerate(cols@res.x):
        for bound in bounds[j]:
            if abs(v-float(bound))<1e-7:
                active_ineq.append((j+1,bound))
    for constraints in itertools.combinations(active_ineq,k-1):
        rows = [(0,F(1)),*constraints]
        a = sp.Matrix([[col[i] for col in exact_cols] for i,_ in rows])
        if a.det()==0:
            continue
        w = [F(x) for x in a.inv()*sp.Matrix([b for _,b in rows])]
        m = [sum(z*v for z,v in zip(w,column)) for column in zip(*exact_cols)]
        if min(w)<0 or m[0]!=1 or not all(l<=v<=h for v,(l,h) in zip(m[1:],bounds)):
            continue
        p = sum((v for x,v in zip(atoms,w) if x>=2),F(0))
        return dict(nodes=list(map(str,atoms)),weights=list(map(str,w)),moments=list(map(str,m[1:])),
                    probability_exact=str(p),lower=jt.old.outward_float(p,-1),grid_status=res.message)
    raise ValueError(f'LP basis could not be reconstructed: {k} atoms, {len(active_ineq)} active rows')


def fit(model, sample, block, seed):
    center,sd,q,lo,hi = joint_box(features(sample),weights(block,seed))
    bounds = jt.old.outward_box(np.column_stack([lo,hi]))
    for j in NONNEG:
        bounds[j]=(max(bounds[j][0],F(0)),bounds[j][1])
    true_center = jt.moments(sample)[1:]
    assert all(l<=v<=h for v,(l,h) in zip(true_center,bounds))
    cert = model.certificate(bounds)
    witness = feasible_witness(bounds,sample)
    assert F(witness['probability_exact'])<=F(cert['upper_exact'])
    return dict(N=N,block=block,draws=B,seed=seed,nominal=LEVEL,critical=q,center=center.tolist(),
                bootstrap_sd=sd.tolist(),ranges=[[str(l),str(h)] for l,h in bounds],
                certificate=cert,witness=witness)


def run(freeze=False):
    nav,loss=load_daily()
    dates=[r['date'] for r in nav]
    model=RobustDual()
    out={}
    for cutoff,configs in [('2026-11-23',[(BLOCK,SEED),(3,SEED),(8,SEED),(BLOCK,SEED+1)]),
                           ('2026-11-24',[(BLOCK,SEED)])]:
        i=dates.index(cutoff)
        sample=loss[i-N:i]
        if cutoff=='2026-11-23':
            with (PRIOR.parent/'fcf_bootstrap_v0_2'/'returns_h1.csv').open() as f:
                assert sample==[-F(row['return_pct_exact']) for row in csv.DictReader(f)]
        fixed=jt.certified_fit(jt.JointDual(),jt.moments(sample))
        out[cutoff]=dict(start=dates[i-N],end=cutoff,fields=NAMES,fixed=fixed,configs=[])
        for b,s in configs:
            result=fit(model,sample,b,s)
            out[cutoff]['configs'].append(result)
            print(cutoff,b,s,result['witness']['lower'],result['certificate']['upper'],flush=True)
    results_file=P/'ranges.json'
    encoded=json.dumps(out,ensure_ascii=False,indent=2)
    locked=P/'preclose_lock.json'
    if locked.exists() and hashlib.sha256(encoded.encode()).hexdigest()!=json.loads(locked.read_text())['ranges_sha256']:
        (P/'ranges_recomputed.json').write_text(encoded)
        raise ValueError('Recomputed output differs from the dated lock. Preserved the original and wrote ranges_recomputed.json.')
    results_file.write_text(encoded)
    with (P/'joint_ranges.csv').open('w',newline='') as dest:
        writer=csv.writer(dest)
        writer.writerow(['window_end','block_days','bootstrap_seed','moment','estimate','joint_lower','joint_upper'])
        for day,result in out.items():
            for c in result['configs']:
                for i,(lo,hi) in enumerate(c['ranges']):
                    writer.writerow([day,c['block'],c['seed'],NAMES[i],c['center'][i],float(F(lo)),float(F(hi))])
    if freeze:
        cutoff='2026-11-24'
        item=out[cutoff]['configs'][0]
        prev=nav[dates.index(cutoff)]
        payload=dict(day='2026-11-25',cutoff=cutoff,prior_nav=prev['nav'],prior_cumulative=prev['cumulative_nav'],
                     target='one-day total return <= -0.02, with any ex-day cash added',
                     threshold_wealth_exact=str(F(prev['nav'])*F(98,100)),
                     nominal=LEVEL,block=BLOCK,draws=B,seed=SEED,
                     original_robust_exact=out['2026-11-23']['configs'][0]['certificate']['upper_exact'],
                     today_robust_exact=item['certificate']['upper_exact'],
                     today_fixed_exact=out[cutoff]['fixed']['upper_exact'],
                     ranges_sha256=hashlib.sha256(results_file.read_bytes()).hexdigest(),
                     input_sha256=hashlib.sha256((PRIOR/'nav.csv').read_bytes()).hexdigest())
        freeze_file=P/'preclose_lock.json'
        if freeze_file.exists():
            old=json.loads(freeze_file.read_text())
            assert all(old[k]==v for k,v in payload.items())
        else:
            now=dt.datetime.now(dt.timezone(dt.timedelta(hours=8)))
            if now>=dt.datetime(2026,11,25,15,tzinfo=now.tzinfo):
                raise ValueError('New pre-close timestamp unavailable after the close')
            payload['locked_at']=now.isoformat(timespec='seconds')
            with freeze_file.open('x') as f:
                json.dump(payload,f,indent=2)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--freeze',action='store_true')
    run(parser.parse_args().freeze)
