"""Frozen slopes, estimated through 2023. Evaluate on future daily returns, 2024 onward."""
from regimes import np, P, read_panel, joint_rows, EDGES, LAGS, PERIODS, SEED, B, save, write
from common import block_means
from evaluate import simultaneous

def design(now,flag,src,dst):
    z=np.column_stack((np.ones(len(now)),now[:,-1],now[:,dst]))
    return np.column_stack((z,z*flag[:,None],now[:,src],flag*now[:,src]))

def run():
    d,p=read_panel()
    pre=joint_rows(d,p,(PERIODS[0][0],PERIODS[1][1]))
    post=joint_rows(d,p,PERIODS[2])
    cal,sel,today,future,state,_=post
    _,_,past,y0,s0,_=pre
    family={}
    records=[]
    for kind in ['market','source']:
        for side in ['sector_first','stock_first']:
            # For each day and lag aggregate errors over the 300 equally weighted ordered pairs.
            ss=np.zeros((len(cal),2,6,4))
            for src,dst in EDGES:
                if (src<10)!=(side=='sector_first'):continue
                col=-1 if kind=='market' else src
                f0=s0[:,col]
                f1=state[:,col]
                valid=np.isfinite(f0)
                a=design(past[valid],f0[valid],src,dst)
                b=design(today,f1,src,dst)
                losses=[]
                for dim in (6,7,8):
                    # State-specific intercept, market and target controls in every specification.
                    beta=np.linalg.lstsq(a[:,:dim],y0[valid,:,dst],rcond=None)[0]
                    losses.append((future[:,:,dst]-b[:,:dim]@beta)**2)
                for g in (0,1):
                    take=f1==g
                    slot=np.flatnonzero(sel)[take]
                    ss[slot,g,:,0]+=1
                    ss[slot,g,:,1:]+=np.stack([m[take] for m in losses],axis=2)
            table=ss.reshape(len(cal),-1)
            samples=np.vstack((table.mean(0),block_means(table,20))).reshape(B+1,2,6,4)
            assert samples.min()>0
            for g in [0,1]:
                for u,lag in enumerate(LAGS):
                    raw=samples[:,g,u]
                    mse=raw[:,1:]/raw[:,:1]
                    for label,num,den in [('add_source',1,0),('allow_shift',2,1),('shift_vs_no_source',2,0)]:
                        key=f'{kind}_{side}_{g}_{lag}_{label}'
                        skill=100*(1-mse[:,num]/mse[:,den])
                        family[key]=skill
                        lo,hi=np.quantile(skill[1:],[.025,.975])
                        records.append(dict(test=key,kind=kind,side=side,shock=g,lag=lag,compare=label,
                            n_pairs_days=int(round(raw[0,0]*len(cal))),mse_model=mse[0,num],mse_control=mse[0,den],
                            improvement_pct=skill[0],lo=lo,hi=hi))
    sim=simultaneous(family)
    for r in records:
        _,r['sim_low'],r['sim_high'],r['p_adjusted']=sim['estimates'][r['test']]
    write('edge_oos.csv',records)
    agg={}
    for g in [0,1]:
        for comparison in ['add_source','allow_shift','shift_vs_no_source']:
            group=[r for r in records if r['shock']==g and r['compare']==comparison]
            vals=[float(r['improvement_pct']) for r in group]
            agg[f'{g}_{comparison}']=dict(n=len(vals),num_positive=sum(v>0 for v in vals),
                   median_pct=float(np.median(vals)),min_pct=min(vals),max_pct=max(vals),
                   confirmed_positive=sum(r['sim_low']>0 for r in group),confirmed_loss=sum(r['sim_high']<0 for r in group))
    save('edge_oos_summary.json',dict(n_pre=len(past),n_test=len(today),family=len(records),critical=sim['critical'],scores=agg))
    print('Frozen -> late, shock days',agg['1_allow_shift'],agg['1_shift_vs_no_source'])

if __name__=='__main__':run()
