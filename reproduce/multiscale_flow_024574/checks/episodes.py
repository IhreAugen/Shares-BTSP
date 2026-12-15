"""Post-replay sensitivity of the 23/27 observation. Use archived daily forecasts only."""
from pathlib import Path
import sys,csv,itertools,math
P=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(P))
from common import np,write,save,block_means,daily
from assemble import read_panel,MARKET

def cluster_effect(gap,t,delta):
    labels=np.cumsum(np.r_[1,np.diff(t)>=gap])-1
    blocks=np.unique(labels)
    means=np.array([delta[labels==j].mean() for j in blocks])
    raw=np.array([delta[labels==j].sum() for j in blocks])
    combos=np.array(list(itertools.product([-1,1],repeat=len(means))))
    signs=np.abs((combos@means)/len(means))
    p=float(np.mean(signs>=abs(means.mean())-1e-12))
    return dict(cluster_gap=gap,groups=len(means),groups_gain=int((raw>0).sum()),
          groups_loss=int((raw<0).sum()),groups_tie=int((raw==0).sum()),equal_group_delta=means.mean(),
          leave_group_out_low=min(delta[labels!=g].mean() for g in blocks),
          leave_group_out_high=max(delta[labels!=g].mean() for g in blocks),
          sign_flip_states=len(signs),symmetric_group_p=p)

def run():
    d,p=read_panel()
    with (P/'simple_fund_signals.csv').open() as fp:rows=list(csv.DictReader(fp))
    t=np.searchsorted(d,[r['day'] for r in rows])
    assert np.all(np.diff(t)==1)
    r=daily(p[MARKET])
    amplitude=abs(r[t])/np.array([np.sqrt(np.mean(r[s-60:s]**2)) for s in t])
    shock=amplitude>=1.5
    assert np.array_equal(shock,np.array([r['shock']=='1.0' for r in rows]))
    keys=list(rows[0])[4:]
    y=np.array([float(r['actual']) for r in rows])
    assert not np.any(y==0)
    hit={k:(y*np.array([float(r[k]) for r in rows])>0).astype(float) for k in keys}
    contrasts=[];bands=[];sensitivity=[]
    for k in keys:
        if k=='rv':continue
        gain=hit['rv']-hit[k]
        for gap in [5,10,20]:
            change=gain[shock]
            contrasts.append(dict(model='rv',control=k,n=len(change),wins=int((change>0).sum()),losses=int((change<0).sum()),
                    **cluster_effect(gap,t[shock],change)))
        for length in [10,20,40]:
            # Exactly the calendar of the main fund bootstrap, including its early and end gaps.
            start=np.searchsorted(d,'20260317')
            a=np.zeros((np.searchsorted(d,'20261210')-start,4))
            a[t-start]=np.column_stack((shock,~shock,shock*gain,(~shock)*gain))
            arr=np.vstack((a.mean(0),block_means(a,length)))
            assert np.min(arr[:,:2])>0
            q=arr[:,2]/arr[:,0]-arr[:,3]/arr[:,1]
            lo,hi=np.quantile(q[1:],[.025,.975])
            bands.append(dict(model='rv',control=k,block=length,delta_shock=gain[shock].mean(),
                 delta_calm=gain[~shock].mean(),additional_shock_gain=q[0],low=lo,high=hi))
    # Holm across the ten controls for each clustering choice. Does not remove post hoc selection.
    for gap in [5,10,20]:
        fam=sorted((r for r in contrasts if r['cluster_gap']==gap),key=lambda r:r['symmetric_group_p'])
        padj=0.
        for j,x in enumerate(fam):
            padj=max(padj,min(1.,x['symmetric_group_p']*(len(fam)-j)))
            x['holm_p']=padj
    for threshold in (1.25,1.5,2.0):
        event=amplitude>=threshold
        for k in keys:
            sensitivity.append(dict(threshold=threshold,model=k,n=int(event.sum()),hits=int(hit[k][event].sum()),
                      accuracy=hit[k][event].mean(),accuracy_calm=hit[k][~event].mean()))
    write('checks/episode_comparisons.csv',contrasts)
    write('checks/event_gain_interactions.csv',bands)
    write('checks/threshold_sensitivity.csv',sensitivity)
    print('episodes',len(contrasts),'conditional contrasts',len(bands),'threshold sensitivity',len(sensitivity))
if __name__=='__main__':run()
