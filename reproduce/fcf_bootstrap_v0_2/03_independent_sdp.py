"""Cross-check fixed and uncertain moment bounds with SDP, grid LP and exact polynomials."""
import csv
import importlib
import json
import warnings
from fractions import Fraction as F
from pathlib import Path
import numpy as np
import sympy as sp
from scipy.optimize import linprog
from moment_sdp import (candidate, primal, rational_certificate, singular_fixed,
                        outward_box, outward_float, is_majorant, nonnegative_halfline)
from stat_utils import confidence_boxes

P = Path(__file__).resolve().parent
data = importlib.import_module('02_recompute')
SCALES={1:F(1),5:F(2)}
BLOCK={1:5,5:10}


def grid_lp(x,m,c,d,S,n,side=-1):
    """Finite primal grid is a diagnostic approximation, never a global upper bound."""
    g=np.unique(np.r_[np.linspace(-S,S,n),list(map(float,x)),float(c)])
    W=g[None,:]**np.arange(2*d+1)[:,None]
    # Complement for a closed left event is a STRICT right event.
    obj=((g<=float(c)) if side==-1 else (g>float(c))).astype(float)
    res=linprog(-obj,A_eq=W,b_eq=list(map(float,m[:2*d+1])),bounds=(0,None),method='highs')
    if not res.success: return {'status':res.message}
    answer={'value':float(obj@res.x),'moment_residual':float(np.max(np.abs(W@res.x-np.array(list(map(float,m[:2*d+1])))))),'n_grid':len(g),'outer_radius':S}
    active=np.flatnonzero(res.x>1e-10)
    # Reconstruct an exact feasible atomic measure from the LP basis (if possible).
    nodes=[F(str(g[i])) for i in active]
    k=len(nodes)
    if k<=2*d+1:
        an=sp.Matrix(k,k,lambda i,j:sp.Rational(nodes[j].numerator,nodes[j].denominator)**i)
        w=an.inv()*sp.Matrix([sp.Rational(z.numerator,z.denominator) for z in m[:k]])
        weights=[F(int(z.p),int(z.q)) for z in w]
        if all(z>=0 for z in weights) and all(sum(a*z**i for a,z in zip(weights,nodes))==m[i] for i in range(2*d+1)):
            val=sum((a for a,z in zip(weights,nodes) if (z<=c if side==-1 else z>c)),F(0))
            answer.update({'witness_probability_exact':str(val),'witness_probability_float':outward_float(val,-1),
                           'nodes':list(map(str,nodes)),'weights':list(map(str,weights))})
        else: answer['witness_error']='rounded grid basis not an exact feasible measure'
    else: answer['witness_error']='too many active grid nodes'
    return answer


def both(d,c,side,m=None,box=None):
    p,v,status=candidate(d,c,side,m=m,box=box)
    cert=rational_certificate(p,c,side,m=m,box=box)
    pr=primal(d,c,side,m=m,box=box)
    return {'solver_candidate':v,'candidate_status':status,'primal':pr,'certificate':cert,
            'cert_minus_primal':cert['objective_float']-pr['value']}


def check_synthetic():
    results=[]
    # Exact threshold-boundary regression: a double-closed split can assign atoms to either side.
    examples=[('symmetric_two_atom', [F(-1),F(1)], [F(-1),F(-1,2),F(1)]),
              ('point_mass', [F(0)]*4,[F(-1),F(0),F(1)])]
    for name,x,thresholds in examples:
        m=data.moments(x)
        for c in thresholds:
            exact=singular_fixed(m,c)
            pr={}
            for s in (-1,1):
                try: pr[str(s)]=primal(2,c,s,m=m)
                except Exception as exc: pr[str(s)]={'error':str(exc)}
            observed={'case':name,'c':str(c),'exact':exact,'split_sdp':pr}
            assert exact['closed_le']==sum(v<=c for v in x)/len(x)
            assert exact['open_lt']==sum(v<c for v in x)/len(x)
            results.append(observed)
    # Verify the exact checker catches tiny negative pockets between grid points and far tails.
    test_polys=[([F(1),0,-2,0,1],True), ([F(1)-F(1,10**14),0,-2,0,1],False), ([1,0,-F(1,10**12)],False),([0,0,1],True),([0,-1,1],False)]
    for coeff,want in test_polys:
        got=nonnegative_halfline(coeff); assert got==want
        results.append({'case':'exact_checker','coeff':list(map(str,coeff)),'expected':want,'actual':got})
    # Non-singular normal moments, independent quadratic analytic truth.
    m=[F(1),F(0),F(1),F(0),F(3)]
    for c in [F(-1,2),F(-2)]:
        q=both(1,c,-1,m=m)
        truth=float(data.cantelli(m,c)[1]); assert abs(q['certificate']['certified_upper']-truth)<2e-6
        results.append({'case':'normal_second_order','threshold':float(c),'analytic':truth,'numerical':q})
    return results


def run():
    rows=data.load_nav(); out=[]; details=[]; boxes={}; errors=[]
    synthetic=check_synthetic()
    (P/'03_synthetic.json').write_text(json.dumps(synthetic,indent=2))
    for h in (1,5):
        x=[z/SCALES[h] for z in data.returns(rows,h)]; m=data.moments(x)
        # Separate seeds / identical B per horizon; joint 95% per horizon,
        # and 97.5% each for two-horizon Bonferroni simultaneous coverage.
        c95=confidence_boxes(x,BLOCK[h],4000,np.random.default_rng(245740+h),alpha=.05)
        c975=confidence_boxes(x,BLOCK[h],4000,np.random.default_rng(245740+h),alpha=.025)
        choices={'fixed':None, 'marginal95':outward_box(c95['marginal']),
                 'joint95_horizon':outward_box(c95['simultaneous']),
                 'joint975_horizon':outward_box(c975['simultaneous'])}
        boxes[str(h)]={'scale':str(SCALES[h]),'block':BLOCK[h],'n':len(x), 'B':4000,'seed':245740+h,
                       'center':list(map(float,m[1:])), 'critical95':c95['critical'],'critical975':c975['critical'],
                       'sets':{key:[[str(a),str(b)] for a,b in val] for key,val in choices.items() if val is not None}}
        (P/'03_confidence_boxes.json').write_text(json.dumps(boxes,indent=2))
        for name,box in choices.items():
            for c0 in data.THRESHOLD[h]:
                c=c0/SCALES[h]; row={'h':h,'threshold_pct':float(c0),'set':name,
                      'empirical':sum(a<=c for a in x)/len(x)}
                detail={'h':h,'threshold_pct':float(c0),'set':name,'degrees':{}}
                for d in (1,2):
                    kw={'m':m} if box is None else {'box':box}
                    D={}
                    for side in (-1,1):
                        label='left' if side==-1 else 'right'
                        try: D[label]=both(d,c,side,**kw)
                        except Exception as exc:
                            errors.append({'h':h,'c':float(c0),'set':name,'d':d,'side':side,'error':repr(exc)}); D[label]={'error':repr(exc)}
                    detail['degrees'][str(2*d)]=D
                    if any('error' in q for q in D.values()): continue
                    row[f'upper{2*d}_raw_cert']=D['left']['certificate']['certified_upper']
                    row[f'lower{2*d}_raw_cert']=outward_float(1-F(D['right']['certificate']['certified_upper_exact']),-1)
                    row[f'primal_upper{2*d}']=D['left']['primal']['value']
                    row[f'primal_lower_closed_complement{2*d}']=1-D['right']['primal']['value']
                    row[f'max_cert_gap{2*d}']=max(abs(q['cert_minus_primal']) for q in D.values())
                    if box is None:
                        detail['degrees'][str(2*d)]['grid_left']=[grid_lp(x,m,c,d,S,n) for S,n in [(3,1501),(6,6001),(12,12001)]]
                        detail['degrees'][str(2*d)]['grid_right_strict']=[grid_lp(x,m,c,d,S,n,side=1) for S,n in [(3,1501),(6,6001),(12,12001)]]
                    elif d==1:
                        try:
                            row['upper2_projected_full_box_psd_numeric']=primal(1,c,-1,box=box,projection=True)['value']
                            row['lower2_projected_full_box_psd_numeric']=1-primal(1,c,1,box=box,projection=True)['value']
                        except Exception as exc: errors.append({'projection_error':repr(exc),'h':h,'c':float(c0),'set':name})
                if 'upper4_raw_cert' in row and 'upper2_raw_cert' in row:
                    row['upper2']=row['upper2_raw_cert']; row['lower2']=row['lower2_raw_cert']
                    # Nested certificates; retaining lower degree is always valid for degree 4.
                    row['upper4']=min(row['upper2'],row['upper4_raw_cert'])
                    row['lower4']=max(row['lower2'],row['lower4_raw_cert'])
                    row['upper4_fallback_to_2']=row['upper2']<row['upper4_raw_cert']
                    row['lower4_fallback_to_2']=row['lower2']>row['lower4_raw_cert']
                    if not row['lower4']-1e-12<=row['empirical']<=row['upper4']+1e-12 and box is None:
                        errors.append({'fixed_bounds_exclude_empirical':row})
                details.append(detail);out.append(row)
                # Each threshold is checkpointed for interruption recovery.
                (P/'03_details_certificates.json').write_text(json.dumps(details,indent=2))
                (P/'03_errors.json').write_text(json.dumps(errors,indent=2))
        print('completed horizon',h,flush=True)
    # v0.1 comparison only after independent computation.
    old4={1:[60.22,33.97,8.56,2.50],5:[65.42,47.81,14.76,4.07]}
    old_robust={1:[89.53,55.00,17.10,5.86]}
    for h in (1,5):
        for row,val in zip([r for r in out if r['h']==h and r['set']=='fixed'],old4[h]):
            row['v01_display_upper4_pct']=val
            if 'upper4' in row: row['delta_upper4_pp']=100*row['upper4']-val
        if h in old_robust:
            for row,val in zip([r for r in out if r['h']==h and r['set']=='marginal95'],old_robust[h]):
                row['v01_display_robust_upper4_pct']=val
                if 'upper4' in row: row['delta_robust_upper4_pp']=100*row['upper4']-val
    keys=list(dict.fromkeys(k for row in out for k in row))
    with (P/'03_bounds_v02.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(out)
    metadata={'python':__import__('sys').version,'numpy':np.__version__,'cvxpy':__import__('cvxpy').__version__,
              'scipy':__import__('scipy').__version__,'sympy':__import__('sympy').__version__,
              'solver':'CLARABEL','rows':len(out),'errors':errors, 'synthetic_checks':len(synthetic)}
    (P/'03_summary.json').write_text(json.dumps(metadata,indent=2))
    for r in out:
        print(r['h'],r['threshold_pct'],r['set'],*[round(100*r.get(k,float('nan')),6) for k in ('lower2','upper2','lower4','upper4')], 'gap',r.get('max_cert_gap4'))
    if errors: print('Errors recorded:',len(errors))


if __name__=='__main__':
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter('always')
        try: run()
        finally:
            (P/'03_solver_warnings.txt').write_text('\n'.join(f'{w.category.__name__}: {w.message}' for w in captured))
