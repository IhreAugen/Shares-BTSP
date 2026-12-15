"""Exact input moments and Cantelli, independently calculated from the official NAV."""
import csv
import json
from fractions import Fraction as F
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
THRESHOLD = {1: [F('-0.5'), F('-1'), F('-1.5'), F('-2')], 5: [F('-1'), F('-2'), F('-3'), F('-4')]}


def load_nav(name='nav_reconstructed_50.csv'):
    with (ROOT / name).open() as f:
        return list(csv.DictReader(f))


def returns(rows, h):
    """x=100*(V[t+h]/V[t]-1), exact percentage points."""
    nav = [F(r['nav']) for r in rows]
    return [(nav[j+h]/nav[j] - 1)*100 for j in range(len(nav)-h)]


def moments(x, degree=4):
    return [sum(v**k for v in x)/len(x) for k in range(degree+1)]


def cantelli(m, c):
    mean, var = m[1], m[2]-m[1]**2
    if var == 0:
        return int(mean <= c), int(mean <= c)
    upper = F(1) if c >= mean else var/(var+(mean-c)**2)
    safe_lower = F(0) if c <= mean else (c-mean)**2/(var+(c-mean)**2)
    return safe_lower, upper


def run():
    rows = load_nav()
    sample = {}
    result = []
    for h in (1, 5):
        x = returns(rows, h)
        m = moments(x)
        sd = (float(m[2]-m[1]**2))**.5
        sample[str(h)] = {'n': len(x), 'mean_percent': float(m[1]), 'sd_population_percent': sd,
                          'sd_sample_percent': sd*np.sqrt(len(x)/(len(x)-1)),
                          'moments_percent_units_float': list(map(float, m)), 'moments_exact': list(map(str,m)),
                          'moment_matrix_eigenvalues': np.linalg.eigvalsh([[float(m[i+j]) for j in range(3)] for i in range(3)]).tolist(),
                          'min': float(min(x)), 'max': float(max(x))}
        with (ROOT / f'returns_h{h}.csv').open('w', newline='') as f:
            w = csv.writer(f); w.writerow(['start_date','end_date','return_pct','return_pct_exact'])
            w.writerows((rows[j]['date'],rows[j+h]['date'],float(v),str(v)) for j,v in enumerate(x))
        for c in THRESHOLD[h]:
            lo, hi = cantelli(m, c)
            result.append({'h':h,'threshold_pct':float(c), 'n':len(x),'count_le':sum(v<=c for v in x),
                           'count_equal':sum(v==c for v in x),'empirical':sum(v<=c for v in x)/len(x),
                           'cantelli_lower':float(lo),'cantelli_upper':float(hi)})
    # Reference comparison is downstream only. It never changes the calculations.
    old = {1: [(28.57,73.71),(12.24,36.56),(2.04,19.42),(0,11.63)],5:[(35.56,87.14),(17.78,47.81),(4.44,25.58),(0,15.15)]}
    for row, (freq, ub) in zip(result, old[1]+old[5]):
        row['v01_display_empirical_pct']=freq; row['v01_display_upper2_pct']=ub
        row['delta_empirical_percentage_points']=100*row['empirical']-freq
        row['delta_cantelli_percentage_points']=100*row['cantelli_upper']-ub
    with (ROOT / '02_recompute_bounds.csv').open('w', newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(result[0])); w.writeheader(); w.writerows(result)
    doc={'status':'Independent reconstruction of displayed inputs/second-order outputs; original implementation unavailable','sample':sample, 'rows':result}
    (ROOT/'02_recompute_results.json').write_text(json.dumps(doc,indent=2))
    print(json.dumps(doc,indent=2))


if __name__ == '__main__': run()
