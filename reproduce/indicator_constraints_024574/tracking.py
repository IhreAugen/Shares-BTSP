"""Exact relative wealth and a historical, frozen ETF-factor fit in log-loss points."""
import csv
import json
import math
from fractions import Fraction as F

from bounds import P, np
from scipy.stats import beta as beta_distribution


def one_sided_upper(k,n):
    return 1. if k==n else float(beta_distribution.ppf(.95,k+1,n-k))


def run():
    with (P/'daily.csv').open() as src: rows=list(csv.DictReader(src))
    dates=np.array([r['day'] for r in rows])
    returns=[[F(r[field]) for r in rows] for field in ('fund_return','etf_return')]
    # -100*log(total return gross factor), add dividends at the ex-date upstream.
    lf,le=[-100*np.log1p(np.asarray(a,dtype=float)) for a in returns]
    z=lf-le
    z_direct=np.array([-100*math.log(float((1+r)/(1+s))) for r,s in zip(*returns)])
    assert np.max(abs(z-z_direct))<2e-12
    event=np.array([r<=F(-2,100) for r in returns[0]])
    threshold=-100*math.log(.98)
    assert np.array_equal(event,lf>=threshold)
    margin=.25
    etf_event=le>=threshold-margin
    residual_event=z>=margin
    covered=etf_event|residual_event
    assert np.all(covered|~event)
    earlier=dates<='2026-09-07'
    xe,xf=le[earlier],lf[earlier]
    slope=float((xe-xe.mean())@(xf-xf.mean())/((xe-xe.mean())@(xe-xe.mean())))
    intercept=float(xf.mean()-slope*xe.mean())
    residual=lf-intercept-slope*le
    assert abs(np.mean(residual[earlier]))<1e-13 and abs(xe@residual[earlier])<1e-12
    assert slope>0
    factor_trigger=(threshold-intercept-margin)/slope
    assert np.all(~event | (le>=factor_trigger) | (residual>=margin))
    v_pre=float(np.mean(residual[earlier]**2))
    # The same-day fit needs prices at the end of the day. Fit a separate lag-one
    # regression using only information available at the preceding close.
    lag=xe[:-1]
    response=xf[1:]
    lag_slope=float((lag-lag.mean())@(response-response.mean())/((lag-lag.mean())@(lag-lag.mean())))
    lag_intercept=float(response.mean()-lag_slope*lag.mean())
    lag_error=lf[1:]-lag_intercept-lag_slope*le[:-1]
    constant_error=lf[1:]-response.mean()
    # Proxy diagnostic under a constant-drift, constant-variance *continuous* specification.
    # Neither sample estimates nor daily sums imply pathwise future bracket caps.
    a_pre=float(z[earlier].mean()); q_pre=float(z[earlier].var())
    surrogate_exp=math.exp(-(margin-a_pre)**2/(2*q_pre))
    intervals=dict(pre=earlier,focal=(dates>'2026-09-07')&(dates<='2026-11-23'),
                   new=(dates>'2026-11-25')&(dates<='2026-12-10'))
    out={}
    for name,mask in intervals.items():
        x,y,u,err=lf[mask],le[mask],z[mask],residual[mask]
        qf,qe,cross=float(x@x),float(y@y),float(x@y)
        qz=float(u@u)
        assert abs(qz-(qf+qe-2*cross))<1e-10
        n=len(x); k=int(sum(covered[mask]))
        lag_rmse=float(np.sqrt(np.mean(lag_error[mask[1:]]**2)))
        constant_rmse=float(np.sqrt(np.mean(constant_error[mask[1:]]**2)))
        # Use the empirical law of this period for BOTH the ETF and the residual.
        # This evaluates the inequality, not the uncertainty of the inputs.
        assert err.mean()<margin
        etf_tail=float(np.mean(y>=factor_trigger))
        cantelli=float(err.var()/(err.var()+(margin-err.mean())**2))
        assert np.mean(err>=margin)<=cantelli+1e-14
        assert np.mean(event[mask])<=etf_tail+cantelli+1e-14
        out[name]=dict(n=n,first_date=dates[mask][0],last_date=dates[mask][-1],
            corr=float(np.corrcoef(x,y)[0,1]),raw_gap_mean_log_pp=float(u.mean()),raw_gap_sd_log_pp=float(u.std()),
            raw_gap_max_abs=float(np.max(abs(u))),raw_gap_rv=qz,rv_f=qf,rv_etf=qe,cross_sum=cross,
            frozen_factor_rmse_log_pp=float(np.sqrt(np.mean(err**2))),frozen_factor_bias_log_pp=float(err.mean()),
            frozen_factor_ms_over_calibration=float(np.mean(err**2)/v_pre),
            frozen_factor_resid_corr_with_contemporaneous_etf=float(np.corrcoef(err,y)[0,1]),
            factor_empirical_etf_tail=etf_tail,factor_cantelli_noise_term=cantelli,
            factor_empirical_transfer_bound=min(1,etf_tail+cantelli),
            lag_n=int(mask[1:].sum()),lag_rmse_log_pp=lag_rmse,constant_rmse_log_pp=constant_rmse,
            lag_r2_vs_frozen_mean=1-(lag_rmse/constant_rmse)**2,
            fund_hits=int(sum(event[mask])),etf_cover_hits=int(sum(etf_event[mask])),
            gap_cover_hits=int(sum(residual_event[mask])),union_hits=k,union_empirical=k/n,
            iid_CP95_union_upper=one_sided_upper(k,n),worst_fund_loss_simple_pp=100*max(-float(r) for r,t in zip(returns[0],mask) if t))
    with (P/'paired_indicators.csv').open('w',newline='') as dest:
        wr=csv.writer(dest);wr.writerow(['day','fund_log_loss_pp','ETF_log_loss_pp','log_gap_pp','frozen_factor_resid_pp',
                                         'ETF_cover_event','tracking_gap_cover_event','fund_loss_at_least_2pct'])
        wr.writerows(zip(dates,lf,le,z,residual,etf_event.astype(int),residual_event.astype(int),event.astype(int)))
    data=dict(log_threshold=threshold,margin=margin,unit_ratio_identity_max_error_log_pp=float(np.max(abs(z-z_direct))),
              all_fund_events=int(sum(event)),all_days=len(event),factor_etf_trigger_log_pp=factor_trigger,
              factor_calibration_end='2026-09-07',factor_beta=slope,factor_intercept_log_pp=intercept,
              lag_beta=lag_slope,lag_intercept_log_pp=lag_intercept,lag_baseline_log_pp=float(response.mean()),
              pre_estimated_unit_gap_variance=q_pre,pre_estimated_unit_gap_mean=a_pre,
              hypothetical_exponential_term_using_pre_estimates=surrogate_exp,
              periods=out)
    (P/'tracking.json').write_text(json.dumps(data,indent=2))
    print('pre factor',intercept,slope,'scenario-only exponential term',surrogate_exp)
    for k,v in out.items():
        print(k,v['n'],v['corr'],v['frozen_factor_rmse_log_pp'],v['union_hits'],v['iid_CP95_union_upper'])
        print('Empirical ETF tail + Cantelli residual',v['factor_empirical_etf_tail'],v['factor_cantelli_noise_term'],v['factor_empirical_transfer_bound'])


if __name__=='__main__':run()
