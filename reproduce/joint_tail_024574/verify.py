"""Independent replay. No solver or fitting module is imported."""
import csv
import json
from fractions import Fraction as F
from pathlib import Path

import sympy as sp

P = Path(__file__).resolve().parent
X = sp.Symbol('x')


def nonnegative(poly, lo, hi):
    """Isolate roots in the original loss coordinate, including endpoint sign tests."""
    if poly.is_zero:
        return True
    roots_poly = poly
    for b in (lo,hi):
        if b is None:
            continue
        if poly.eval(b)<0:
            return False
        while roots_poly.degree()>0 and roots_poly.eval(b)==0:
            roots_poly = roots_poly.exquo(sp.Poly(X-b,X,domain=sp.QQ))
    if any(power%2 for _,power in roots_poly.intervals(inf=lo,sup=hi)):
        return False
    if lo is None:
        probes = [hi-j for j in range(1,7)]
    elif hi is None:
        probes = [lo+j for j in range(1,7)]
    else:
        probes = [lo+(hi-lo)*sp.Rational(j,7) for j in range(1,7)]
    return next(poly.eval(at)>0 for at in probes if poly.eval(at)!=0)


def verify_poly(coeff):
    c = [sp.Rational(str(a)) for a in coeff]
    plain = sp.Poly.from_list(c[:5][::-1],X,domain=sp.QQ)
    active = plain+sp.Poly(c[5]*(X-1)+c[6]*(X-1)**2,X,domain=sp.QQ)
    return nonnegative(plain,None,1) and nonnegative(active,1,2) and nonnegative(active-1,2,None)


def features(x):
    d = (x-1) if x>1 else F(0)
    return [F(1),x,x*x,x*x*x,x*x*x*x,d,d*d]


def train_moments(values):
    return [sum(col,F(0))/len(values) for col in zip(*(features(x) for x in values))]


def check_fit(cert, m):
    c = list(map(F,cert['joint']['coefficients']))
    assert verify_poly(c)
    upper = sum(ci*mi for ci,mi in zip(c,m))
    assert upper == F(cert['joint']['upper_exact'])
    raw = list(map(F,cert['raw_fourth']['coeff_rational']))+[F(0),F(0)]
    assert verify_poly(raw)
    raw_val = min(1,sum(ci*mi for ci,mi in zip(raw,m)))
    assert raw_val == F(cert['raw_fourth']['certified_upper_exact'])
    var = m[6]-m[5]**2
    cap = var/(var+(1-m[5])**2) if m[5]<1 else F(1)
    assert cap==F(cert['shortfall_exact']) and 0<=upper<=min(cap,raw_val)
    return upper,raw_val,cap


def run():
    shape_tests = [
        ([0,0,0,0,0,1,0],True),                   # h is exactly 1 at the closed event boundary
        ([0,0,0,0,0,F(999999,10**6),0],False),    # failure at x=2
        ([1,0,0,0,-F(1,10**12),0,0],False),       # negative far outside the historical range
        ([0,0,0,0,0,0,0],False),
    ]
    assert all(verify_poly(c)==expected for c,expected in shape_tests)
    pocket = sp.Poly((X-sp.Rational(12345,10000))**2-sp.Rational(1,10**18),X,domain=sp.QQ)
    assert not nonnegative(pocket,1,2)
    with (P/'nav.csv').open() as f:
        nav = list(csv.DictReader(f))
    # Re-derive cash from the change in cumulative-minus-unit NAV, independently
    # of the payout column used by the fitting program.
    returns = [(F(b['cumulative_nav'])-F(a['cumulative_nav']))/F(a['nav'])
               for a,b in zip(nav,nav[1:])]
    days = [r['date'] for r in nav]
    fixed = json.loads((P/'fixed.json').read_text())
    ix = days.index(fixed['train_end'])
    target = train_moments([-100*r for r in returns[ix-49:ix]])
    assert target==list(map(F,fixed['moments_exact']))
    upper,_,_ = check_fit(fixed,target)
    witness = json.loads((P/'witness.json').read_text())
    atoms = list(map(F,witness['nodes']))
    weights = list(map(F,witness['weights']))
    assert len(atoms)==len(weights) and min(weights)>=0 and sum(weights)==1
    realized = [sum(w*features(x)[j] for w,x in zip(weights,atoms)) for j in range(7)]
    assert realized==target
    lower = sum(w for x,w in zip(atoms,weights) if x>=2)
    assert lower==F(witness['probability_exact']) and lower<=upper
    # Replay the original (H,J) covariance PSD condition on the primal witness.
    cross = sum(w*max(x-1,0) for x,w in zip(atoms,weights) if x>=2)
    cov_hj = cross-target[5]*lower
    var_h = target[6]-target[5]**2
    assert cross>=lower and cov_hj**2<=var_h*lower*(1-lower)
    with (P/'rolling.csv').open() as f:
        rows = list(csv.DictReader(f))
    logs = [json.loads(line) for line in (P/'rolling_certificates.jsonl').read_text().splitlines()]
    assert [r['test_end'] for r in rows]==days[50:] and len(logs)==len(rows)==len(returns)-49
    for t,(r,c) in enumerate(zip(rows,logs),start=49):
        assert r['train_start']==days[t-49] and r['train_end']==c['train_end']==days[t]<r['test_end']
        x = [-100*v for v in returns[t-49:t]]
        u,raw,d = check_fit(c,train_moments(x))
        for key,val in [('joint_upper',u),('raw4_upper',raw),('shortfall_upper',d)]:
            # The CSV displays each exact rational rounded outward to binary64.
            delta = F.from_float(float(r[key]))-val
            assert 0<=delta<=F(1,10**15)
        assert int(r['train_hits'])==sum(v>=2 for v in x)
        assert int(r['train_positive_h'])==sum(v>1 for v in x)
        assert int(r['event'])==int(returns[t]<=F(-2,100))
        assert abs(float(r['realized_return_pct'])-100*float(returns[t]))<1e-12
    summary = json.loads((P/'summary.json').read_text())
    past = [r for r in rows if r['test_end']<=fixed['train_end']]
    for key,subset in [('historical_walk_forward',past),
                       ('history_cap_le_1.23pct',[r for r in past if float(r['joint_upper'])<=0.0123]),
                       ('history_cap_le_0.965pct',[r for r in past if float(r['joint_upper'])<=0.00965]),
                       ('after_original_window',[r for r in rows if r['test_end']>fixed['train_end']])]:
        s = summary[key]
        assert len(subset)==s['n'] and sum(int(r['event']) for r in subset)==s['events']
        assert abs(sum(float(r['joint_upper']) for r in subset)-s['sum_upper'])<1e-12
    out = dict(exact_focal_moments=True,upper_verified_on_all_real_numbers=True,
               exact_atomic_witness=True,original_hinge_event_psd_at_witness=True,n_atoms=len(atoms),
               supremum_lower_percent=float(100*lower),supremum_upper_percent=float(100*upper),
               gap_percentage_points=float(100*(upper-lower)),
               fixed_model_shape_regressions=len(shape_tests)+1,
               rolling_joint_certificates=len(rows),rolling_fourth_certificates=len(rows),
               all_chronological_outcomes=True)
    (P/'verification.json').write_text(json.dumps(out,indent=2))
    print(out)


if __name__=='__main__':
    run()
