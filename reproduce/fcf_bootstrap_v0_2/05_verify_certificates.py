"""Independent replay: exact root isolation and rational atomic witness checks.

Does not use the optimizer or the original certificate predicate. Stage 3
certificates are data. Any failure is raised and recorded in the report.
"""
import csv
import gzip
import hashlib
from html.parser import HTMLParser
import importlib
import json
from fractions import Fraction as F
from pathlib import Path
import sympy as sp

P=Path(__file__).resolve().parent; X=sp.Symbol('x'); T=sp.Symbol('t')
data=importlib.import_module('02_recompute'); scales={1:F(1),5:F(2)}


class TableReader(HTMLParser):
    """Independent HTML row parser for the exact NAV snapshot (not regex)."""
    def __init__(self):super().__init__();self.rows=[];self.row=None;self.cell=None
    def handle_starttag(self,tag,attrs):
        if tag=='tr':self.row=[]
        if tag=='td' and self.row is not None:self.cell=[]
    def handle_data(self,s):
        if self.cell is not None:self.cell.append(s)
    def handle_endtag(self,tag):
        if tag=='td' and self.cell is not None:self.row.append(''.join(self.cell).strip());self.cell=None
        if tag=='tr' and self.row is not None:self.rows.append(self.row);self.row=None


def rational(v):
    return sp.Rational(v.numerator,v.denominator)


def check_polynomial(poly):
    """Exact positive-root isolation, not the primary square-free/Sturm test."""
    q=sp.Poly(poly,T,domain=sp.QQ)
    if q.is_zero:return
    values=q.all_coeffs()[::-1]
    assert next(a for a in values if a)!=0
    assert next(a for a in values if a)>0, q
    # Strip zero factors: 0 is an endpoint, not a sign-changing interior root.
    while q.eval(0)==0:q=q.exquo(sp.Poly(T,T))
    for bounds, multiplicity in q.intervals(inf=0):
        assert multiplicity%2==0, (q,bounds,multiplicity)


def verify_majorant(coef,c,side):
    p=sum(rational(a)*X**k for k,a in enumerate(coef))
    for direction in (-1,1):
        check_polynomial(p.subs(X,rational(c)+direction*T)-int(direction==side))


def run():
    a=json.loads((P/'03_details_certificates.json').read_text());b=json.loads((P/'03_confidence_boxes.json').read_text());rows=data.load_nav()
    moment={h:data.moments([v/scales[h] for v in data.returns(rows,h)]) for h in (1,5)}
    ncert=nwit=0; sens=0; oos=0; rounding=0; stress=0; checks=[]; errors=[]
    try:
        meta=json.loads((P/'01_data_results.json').read_text());raw=gzip.decompress((P/'official_nav_source.html.gz').read_bytes());assert hashlib.sha256(raw).hexdigest()==meta['official']['sha256_raw']
        html=TableReader();html.feed(raw.decode('utf-8',errors='replace'))
        raw_rows=sorted(tuple(r) for r in html.rows if len(r)==3 and len(r[0])==10 and '2026-09-07'<=r[0]<='2026-11-23')
        assert raw_rows==[(z['date'],z['nav'],z['cumulative_nav']) for z in rows]
        checks.append('raw official SHA256 and independent row-by-row HTML parsing')
        for row in a:
            h=row['h'];c=F(str(row['threshold_pct']))/scales[h];m=moment[h];fixed=row['set']=='fixed'
            box=None if fixed else [[F(v) for v in line] for line in b[str(h)]['sets'][row['set']]]
            for deg,D in row['degrees'].items():
                d=int(deg)
                for side,name in [(-1,'left'),(1,'right')]:
                    cert=D[name]['certificate'];coef=list(map(F,cert['coeff_rational']));assert len(coef)==d+1
                    verify_majorant(coef,c,side)
                    value=sum(a*z for a,z in zip(coef,m)) if fixed else coef[0]+sum(max(co*lo,co*hi) for co,(lo,hi) in zip(coef[1:],box))
                    assert value==F(cert['objective_exact']); upper=min(F(1),value)
                    assert upper==F(cert['certified_upper_exact']);assert F.from_float(cert['certified_upper'])>=upper
                    ncert+=1
                if fixed:
                    for key in ('grid_left','grid_right_strict'):
                        for g in D[key]:
                            nodes=list(map(F,g['nodes']));weights=list(map(F,g['weights']));assert all(w>=0 for w in weights)
                            assert all(sum(w*x**k for w,x in zip(weights,nodes))==m[k] for k in range(d+1))
                            prob=sum((w for w,x in zip(weights,nodes) if (x<=c if key=='grid_left' else x>c)),F(0));assert prob==F(g['witness_probability_exact'])
                            assert F.from_float(g['witness_probability_float'])<=prob
                            assert prob<=F(D['left' if key=='grid_left' else 'right']['certificate']['certified_upper_exact'])
                            nwit+=1
        checks.append('all stored fund dual coefficients, exact objectives and atomic witnesses')
        from ast import literal_eval
        with (P/'04_block_sensitivity.csv').open() as f:
            for row in csv.DictReader(f):
                h=int(row['h']);c=F(row['threshold_pct'])/scales[h];box=[[F(v) for v in r] for r in literal_eval(row['box'])];upper=[]
                for degree in (2,4):
                    coef=list(map(F,literal_eval(row[f'cert{degree}'])));verify_majorant(coef,c,-1)
                    upper.append(min(F(1),coef[0]+sum(max(z*lo,z*hi) for z,(lo,hi) in zip(coef[1:],box))));sens+=1
                assert F.from_float(float(row['upper2']))>=upper[0] and F.from_float(float(row['upper4']))>=min(upper)
        checks.append('sensitivity box certificates')
        full=data.load_nav('nav_official_full_to_20261123.csv');by_date={v['date']:i for i,v in enumerate(full)}
        for row in json.loads((P/'04_pseudo_oos_certificates.json').read_text()):
            h=row['h'];c=F(str(row['threshold_pct']))/scales[h];box=[[F(v) for v in interval] for interval in row['box']]
            train=full[by_date[row['train_start']]:by_date[row['origin']]+1];assert len(train)==50
            m=data.moments([v/scales[h] for v in data.returns(train,h)])
            for label in ('fixed2','fixed4','joint2','joint4'):
                cert=row[label];coef=list(map(F,cert['coeff_rational']));verify_majorant(coef,c,-1)
                val=sum(a*z for a,z in zip(coef,m)) if label.startswith('fixed') else coef[0]+sum(max(a*lo,a*hi) for a,(lo,hi) in zip(coef[1:],box))
                assert val==F(cert['objective_exact']);assert F.from_float(cert['certified_upper'])>=min(F(1),val);oos+=1
        checks.append('chronological replay exact upper-bound certificates')
        for row in json.loads((P/'06_nav_rounding_sensitivity.json').read_text()):
            h=row['h'];c=F(str(row['threshold_pct']))/scales[h];box=[[F(v) for v in interval] for interval in row['box']]
            for cert in row['certificates'].values():
                coef=list(map(F,cert['coeff_rational']));verify_majorant(coef,c,-1)
                val=coef[0]+sum(max(a*lo,a*hi) for a,(lo,hi) in zip(coef[1:],box));assert val==F(cert['objective_exact']);rounding+=1
        checks.append('NAV rounding sensitivity exact certificates')
        with (P/'06_direct_tail_trials.csv').open() as f:
            for row in csv.DictReader(f):
                h=int(row['h']);c=F(-2 if h==1 else -4)/scales[h];box=[[F(v) for v in interval] for interval in literal_eval(row['box'])]
                coef=list(map(F,literal_eval(row['coeff_rational'])));verify_majorant(coef,c,-1)
                val=coef[0]+sum(max(a*lo,a*hi) for a,(lo,hi) in zip(coef[1:],box));assert val==F(row['objective_exact'])
                assert F.from_float(float(row['certified_upper']))>=min(F(1),val);stress+=1
                assert int(row['covers'])==int(float(row['certified_upper'])>=float(row['true_probability']))
        checks.append('simulation trial certificates and reported coverage flags')
        import baseline_v02 as cli
        for m,c,closed,opened in [([1,0,0],0,1,0),([1,0,1,0,1],-1,F(1,2),0),([1,0,1,0,1],1,1,F(1,2))]:
            for event,p in [('le',closed),('lt',opened)]:
                ans=cli.fixed_probability_interval(m,c,event);assert F(ans['exact_single_probability'])==p
        # PSD alone is not sufficient for every singular truncated moment sequence.
        for invalid in ([1,0,-1],[1,0,0,0,1]):
            try:cli.fixed_probability_interval(invalid,0)
            except ValueError:pass
            else:raise AssertionError('Invalid sequence was accepted')
        checks.append('public API forced-atom endpoint semantics')
    except Exception as exc:
        import traceback
        errors.append({'error':repr(exc),'traceback':traceback.format_exc()})
    out={'independent_exact_certificates_replayed':ncert,'independent_exact_atomic_witnesses_replayed':nwit,
        'block_sensitivity_certificates_replayed':sens,'oos_certificates_replayed':oos,'rounding_certificates_replayed':rounding,
        'simulated_tail_certificates_replayed':stress,'checks':checks,'errors':errors}
    (P/'05_verification.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
    if errors:raise SystemExit(1)


if __name__=='__main__':run()
