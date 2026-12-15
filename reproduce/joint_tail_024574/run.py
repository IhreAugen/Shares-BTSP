"""Fit the frozen 49-day window and replay the same rule one trading day at a time."""
import csv
import json
import math
import traceback
import warnings
from fractions import Fraction as F
from pathlib import Path

from joint_tail import (BASE, JointDual, certified_fit, moments, old, shortfall_bound)
from prepare_data import TRAIN_END

P = Path(__file__).resolve().parent
N = 49
FOCUS = 0.0123


def save(name, value):
    (P/name).write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False))


def raw_fit(m):
    errors = []
    for solver in ['CLARABEL','SCS']:
        try:
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter('always')
                p, value, status = old.candidate(2,2,1,m=m[:5],solver=solver)
            cert = old.rational_certificate(p,F(2),1,m=m[:5])
            cert['numerical'] = dict(solver=solver,status=status,value=value,
                                     warnings=[str(x.message) for x in w],errors=errors)
            return cert
        except Exception as exc:
            errors.append(f'{solver}: {exc!r}')
    raise RuntimeError(errors)


def fit(model, series):
    assert len(series)==N
    m = moments(series)
    raw = raw_fit(m)
    joint = certified_fit(model,m,list(map(F,raw['coeff_rational'])))
    assert F(joint['upper_exact']) <= min(shortfall_bound(m),F(raw['certified_upper_exact']))
    return dict(joint=joint,raw_fourth=raw,shortfall_exact=str(shortfall_bound(m)))


def stats(rows):
    if not rows:
        return {'n':0}
    hits = sum(r['event'] for r in rows)
    caps = [r['joint_upper'] for r in rows]
    # Diagnostic for the conditional null E[Y_t|past] <= U_t. This fixed
    # betting factor tolerates serial dependence under precisely that null.
    score = max_log = 0.
    for r in rows:
        score += math.log1p(r['event'])-math.log1p(r['joint_upper'])
        max_log = max(max_log,score)
    return dict(n=len(rows),first=rows[0]['test_end'],last=rows[-1]['test_end'],
                events=hits,rate=hits/len(rows),sum_upper=sum(caps),average_upper=sum(caps)/len(rows),
                min_upper=min(caps),max_upper=max(caps),
                mean_shortfall=sum(r['shortfall_upper'] for r in rows)/len(rows),
                mean_fourth=sum(r['raw4_upper'] for r in rows)/len(rows),
                zero_cap_hits=sum(r['event'] and r['joint_upper']==0 for r in rows),
                final_e=math.exp(score),peak_e=math.exp(max_log),
                hit_dates=[(r['test_end'],r['realized_return_pct'],r['joint_upper']) for r in rows if r['event']])


def run():
    with (P/'nav.csv').open() as f:
        rows = list(csv.DictReader(f))
    losses = [100*(1-(F(b['nav'])+F(b['cash_per_unit']))/F(a['nav'])) for a,b in zip(rows,rows[1:])]
    dates = [r['date'] for r in rows]
    origin = dates.index(TRAIN_END)
    fixed_x = losses[origin-N:origin]
    with (BASE/'returns_h1.csv').open() as f:
        original = list(csv.DictReader(f))
    assert dates[origin-N]=='2026-09-07'
    assert dates[origin-N+1:origin+1]==[r['end_date'] for r in original]
    assert fixed_x==[-F(r['return_pct_exact']) for r in original]
    fixed = fit(JointDual(),fixed_x)
    fixed.update(train_start=dates[origin-N],train_end=TRAIN_END,
                 features=['1','x','x^2','x^3','x^4','h','h^2'],
                 moments_exact=list(map(str,moments(fixed_x))),n=N,
                 n_positive_h=sum(x>1 for x in fixed_x),n_event=sum(x>=2 for x in fixed_x))
    save('fixed.json',fixed)
    print('Fixed fit',fixed['joint']['upper'],flush=True)
    model = JointDual()
    forecasts = []
    with (P/'rolling.csv').open('w',newline='') as fc,(P/'rolling_certificates.jsonl').open('w') as certs:
        writer = None
        for t in range(N,len(losses)):
            train = losses[t-N:t]
            fitted = fixed if dates[t]==TRAIN_END else fit(model,train)
            joint = fitted['joint']
            # Observe the test outcome only after generating the forecast.
            loss = losses[t]
            rec = dict(train_start=dates[t-N],train_end=dates[t],test_end=dates[t+1],
                       train_positive_h=sum(x>1 for x in train),train_hits=sum(x>=2 for x in train),
                       train_or_test_has_dividend=int(any(F(r['cash_per_unit']) for r in rows[t-N+1:t+2])),
                       joint_upper=joint['upper'],shortfall_upper=old.outward_float(F(fitted['shortfall_exact']),1),
                       raw4_upper=fitted['raw_fourth']['certified_upper'],realized_return_pct=float(-loss),
                       event=int(loss>=2))
            forecasts.append(rec)
            if writer is None:
                writer = csv.DictWriter(fc,fieldnames=list(rec))
                writer.writeheader()
            writer.writerow(rec)
            certs.write(json.dumps({'train_end':dates[t],**{k:fitted[k] for k in
                                    ['joint','raw_fourth','shortfall_exact']}})+'\n')
            fc.flush()
            certs.flush()
    history = [r for r in forecasts if r['test_end']<=TRAIN_END]
    report = {'historical_walk_forward':stats(history),
              'after_original_window':stats([r for r in forecasts if r['test_end']>TRAIN_END]),
              'history_cap_le_1.23pct':stats([r for r in history if r['joint_upper']<=FOCUS]),
              'history_cap_le_0.965pct':stats([r for r in history if r['joint_upper']<=0.00965]),
              'history_no_ex_div_train_or_test':stats([r for r in history if not r['train_or_test_has_dividend']]),
              'history_previous_audit_period':stats([r for r in history if r['train_start']>='2026-02-13']),
              'history_before_original_input':stats([r for r in history if r['test_end']<='2026-09-07'])}
    save('summary.json',report)
    for name,s in report.items():
        print(name, s['n'],s.get('events'),s.get('average_upper'),s.get('sum_upper'),flush=True)


if __name__=='__main__':
    try:
        run()
    except Exception:
        (P/'run_error.txt').write_text(traceback.format_exc())
        raise
