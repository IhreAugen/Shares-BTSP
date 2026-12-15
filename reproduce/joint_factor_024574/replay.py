"""Rolling 49-to-one forecasts, adjacent-window diagnostics and innovation tests."""
import csv

from panel import P, N, np, weights, read_pairs, raw, estimated, box, in_box, envelope, save
from relaxation import PairedPSD, Dual
from scipy.stats import rankdata


def write_csv(name,rows):
    with (P/name).open('w',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def ranking(rows,key):
    score=np.array([r[key] for r in rows],dtype=float)
    hit=np.array([r['hit'] for r in rows],dtype=bool)
    positives=int(hit.sum())
    auc=(rankdata(score)[hit].sum()-positives*(positives+1)/2)/(positives*(len(rows)-positives))
    return dict(auc=float(auc),mean_event_day=float(score[hit].mean()),mean_other_day=float(score[~hit].mean()))


def innovation_test(rows):
    # Block the entire error series to retain persistence from overlapping estimation.
    noise=np.array([r['error'] for r in rows])
    cov=np.array([r['error']*r['etf_surprise'] for r in rows])
    q=np.array([r['est_noise_var'] for r in rows])
    vec=np.column_stack((noise,cov,noise**2-q))
    n=len(rows)
    length=N
    blocks=(n+length-1)//length
    starts=np.random.default_rng(245742).integers(n,size=(4000,blocks))
    sums=np.vstack((np.zeros((1,3)),np.cumsum(np.vstack((vec,vec)),axis=0)))
    widths=np.full(blocks,length)
    widths[-1]=n-length*(blocks-1)
    draws=(sums[starts+widths]-sums[starts]).sum(axis=1)/n
    mean=vec.mean(axis=0)
    sd=draws.std(axis=0,ddof=1)
    critical=float(np.quantile(np.abs((draws-mean)/sd).max(axis=1),.95,method='higher'))
    return dict(n=n,block=length,statistics=['N','N*(V-training_mean_V)','N^2-v'],
           means=mean.tolist(),joint_bootstrap_diagnostic=np.column_stack((mean-critical*sd,mean+critical*sd)).tolist(),
           realized_to_estimated_variance=float((noise@noise)/q.sum()),
           out_of_sample_error_rmse_bp=100*float(np.sqrt(np.mean(noise**2))),
           predicted_rms_bp=100*float(np.sqrt(q.mean())))


def summary(rows):
    critical=[r for r in rows if r['certified_upper']<.01]
    return dict(n=len(rows),start=rows[0]['test'],end=rows[-1]['test'],hits=sum(r['hit'] for r in rows),
                avg_cap=float(np.mean([r['certified_upper'] for r in rows])),
                avg_psd=float(np.mean([r['psd'] for r in rows if r['psd'] is not None])),
                min_cap=min(r['certified_upper'] for r in rows),max_cap=max(r['certified_upper'] for r in rows),
                n_below_1pct=len(critical),hits_below_1pct=sum(r['hit'] for r in critical),
                n_psd_below_1pct=sum(int(r['psd'] is not None and r['psd']<.01) for r in rows))


def window_summary(rows):
    return dict(n=len(rows),**{k:sum(r[k] for r in rows) for k in ('full','fund7','fund_projected','etf','fit','variance')})


def windows(target,band,old):
    ok=in_box(target,band)
    return dict(full=int(ok.all()),fund7=int(in_box(target[:7],old).all()),
                fund_projected=int(ok[:7].all()),etf=int(ok[15:].all()),fit=int(ok[12:15].all()),variance=int(ok[14]))


def run():
    dates,x,t=read_pairs()
    f=raw(x,t)
    wt=weights()
    psd=PairedPSD()
    log=Dual(True)
    plain=Dual(False)
    rows=[]
    paired=[]
    reference=[]
    diagnostics=[]
    prior=sum(dates<='2026-09-07')
    prior_vector=estimated(f[:prior])
    certificate_records=[]
    for i in range(N,len(dates)):
        train=f[i-N:i]
        center,_,q,band,_,old=box(train,wt)
        band=envelope(band)
        old=envelope(old)
        result=psd.solve(band)
        cert=log.upper(band)
        baseline=plain.upper(old)
        projected=plain.upper(band)
        # Match the certified reporting rule evaluated in the simulation study.
        cap=cert['upper']
        if (result['status']!='optimal' or result['logs'] or any(c['logs'] for c in [cert,baseline,projected])
             or result['value'] is None or result['value']>cap+1e-6 or result['max_band_violation']>1e-6):
            diagnostics.append(dict(day=dates[i],**result,upper_logs=cert['logs'],
                                    fund_logs=baseline['logs'],projected_logs=projected['logs']))
        certificate_records.append(dict(test=dates[i],joint=cert,projected=projected,fund7=baseline,
                                        band=band.tolist(),old=old.tolist()))
        # The capped probability above is determined before accessing either next-day NAV.
        a,b,v=center[12:15]
        uf,ve=f[i,7],f[i,9]
        rows.append(dict(first=dates[i-N],last=dates[i-1],test=dates[i],joint_critical=q,
                    certified_upper=cap,psd=result['value'],solver=result['status'],fund7=baseline['upper'],
                    projected=projected['upper'],trailing_sd=float(np.std(x[i-N:i])),
                    trailing_rate=float(np.mean(x[i-N:i]>=2)),a=a,b=b,est_noise_var=v,
                    error=uf-a-b*ve,etf_surprise=ve-center[9],return_pct=-x[i],hit=int(x[i]>=2)))
        if i<=prior:
            reference.append(windows(prior_vector,band,old))
        if i+N<=len(dates):
            target=estimated(f[i:i+N])
            paired.append(dict(train_start=dates[i-N],train_end=dates[i-1],test_start=dates[i],
                          test_end=dates[i+N-1],**windows(target,band,old),
                          future_event_rate=float(np.mean(x[i:i+N]>=2)),initial_cap=cap))
    write_csv('next_day.csv',rows)
    write_csv('future_windows.csv',paired)
    save('rolling_certificates.json',certificate_records)
    metrics={k:ranking(rows,k) for k in ('certified_upper','fund7','projected','trailing_sd','trailing_rate')}
    if all(r['psd'] is not None for r in rows):
        metrics['psd']=ranking(rows,'psd')
    result=dict(all=summary(rows),post_original=summary([r for r in rows if r['test']>'2026-11-23']),
               post_previous=summary([r for r in rows if r['test']>'2026-11-25']),
               prior_reference=window_summary(reference),adjacent=window_summary(paired),
               disjoint=window_summary(paired[::2*N]),scores=metrics,
               noise=innovation_test(rows),diagnostics=diagnostics,
               hits=[dict(day=r['test'],loss=-r['return_pct'],upper=r['certified_upper']) for r in rows if r['hit']])
    save('replay.json',result)
    print(result['all'],result['adjacent'],metrics,len(diagnostics))


if __name__=='__main__':run()
