"""Independent primal search on rational supports, followed by exact weight reconstruction."""
import csv
import json
from fractions import Fraction as F
from pathlib import Path

import numpy as np
import sympy as sp
from scipy.optimize import linprog

P = Path(__file__).resolve().parent
BASE = P.parent/'fcf_bootstrap_v0_2'


def column(x):
    excess = max(F(0),x-1)
    return (F(1), x, x**2, x**3, x**4, excess, excess**2)


def exact_weights(nodes, target):
    cols = [column(x) for x in nodes]
    a = sp.Matrix(cols).T
    if a.cols!=7 or a.rank()!=7:
        raise ValueError('The selected columns do not form a seven-column basis')
    weights = [F(v) for v in a.inv()*sp.Matrix(target)]
    if min(weights)<0 or any(sum(w*c[k] for w,c in zip(weights,cols))!=target[k] for k in range(7)):
        raise ValueError('No exact positive measure on the selected nodes')
    return weights


def run():
    with (BASE/'nav_reconstructed_50.csv').open() as src:
        nav = [F(r['nav']) for r in csv.DictReader(src)]
    sample = [100*(a-b)/a for a,b in zip(nav,nav[1:])]
    target = [sum(row,F(0))/len(sample) for row in zip(*(column(x) for x in sample))]
    # The empirical atoms themselves give a feasible initial distribution.
    best = {'value':sum(x>=2 for x in sample)*F(1,len(sample)),
            'nodes':sample, 'weights':[F(1,len(sample))]*len(sample)}
    step = F(1,100)
    grid = set(sample) | {i*step for i in range(-600,601)}
    rounds = []
    for _ in range(4):
        ordered = sorted(grid)
        a = np.array([column(x) for x in ordered],dtype=float).T
        b = np.asarray(target,dtype=float)
        scale = np.maximum(np.abs(b),0.05)
        event = np.array([float(x>=2) for x in ordered])
        res = linprog(-event,A_eq=a/scale[:,None],b_eq=b/scale,bounds=(0,None),method='highs-ds',
                      options={'primal_feasibility_tolerance':1e-10,'dual_feasibility_tolerance':1e-10})
        info = {'points':len(grid),'scale':str(step),'lp_status':res.message}
        rounds.append(info)
        if not res.success:
            break
        active = [ordered[i] for i in np.flatnonzero(res.x>1e-11)]
        info['nodes'] = list(map(str,active))
        try:
            weights = exact_weights(active,target)
            value = sum((w for w,x in zip(weights,active) if x>=2),F(0))
            info['exact_probability_float'] = float(value)
            if value>best['value']:
                best = dict(value=value,nodes=active,weights=weights)
        except ValueError as exc:
            info['witness_error'] = str(exc)
        step /= 10
        grid.update(x+j*step for x in active for j in range(-15,16))
    obj = dict(rounds=rounds, nodes=list(map(str,best['nodes'])), weights=list(map(str,best['weights'])),
               probability_exact=str(best['value']), probability_display=float(best['value']))
    (P/'witness.json').write_text(json.dumps(obj,indent=2))
    print([(z['scale'],z.get('exact_probability_float'),z.get('witness_error')) for z in rounds])
    print('best lower witness',float(best['value']))


if __name__=='__main__':
    run()
