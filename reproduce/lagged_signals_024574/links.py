"""Same-day association and directional lag tests via the joint moment matrix."""
from common import np, read, daily, write, save, block_means, STOCKS, SECTORS, MARKET, OOS


def moments(rows):
    good=np.isfinite(rows).all(1)
    data=np.where(good[:,None],rows,0.)
    i,j=np.triu_indices(data.shape[1])
    return np.column_stack((good,data,data[:,i]*data[:,j]))


def covariance(stats,n):
    scaled=stats[:,1:]/stats[:,:1]
    mean=scaled[:,:n]
    i,j=np.triu_indices(n)
    gram=np.empty((len(stats),n,n))
    gram[:,i,j]=gram[:,j,i]=scaled[:,n:]
    return gram-mean[:,:,None]*mean[:,None,:]


def partial(cov,n):
    """For each destination, regress both innovations on its own lag and the market."""
    out=[]
    for target in range(n):
        control=[target,n]
        y=n+1+target
        source=[i for i in range(n) if i!=target]
        z=source+[y]
        known=cov[:,control][:,:,control]
        cross=cov[:,z][:,:,control]
        residual=cov[:,z][:,:,z]-cross@np.linalg.solve(known,cross.swapaxes(1,2))
        diag=residual.diagonal(axis1=1,axis2=2)
        out.append(residual[:,:-1,-1]/np.sqrt(diag[:,:-1]*diag[:,-1:]))
    return np.concatenate(out,axis=1)


def corr(cov):
    std=np.sqrt(np.diag(cov))
    return cov/np.outer(std,std)


def study(dates,levels,universe):
    n=len(universe)
    r=daily(np.column_stack([levels[k] for k in universe]))
    market=daily(levels[MARKET])
    rows=np.column_stack((r[:-1],market[:-1],r[1:]))
    past=moments(rows[dates[1:]<OOS])
    test=moments(rows[dates[:-1]>=OOS])
    train_cov=covariance(past.mean(0)[None,:],2*n+1)
    test_cov=covariance(np.vstack((test.mean(0),block_means(test,20))),2*n+1)
    lag=partial(test_cov,n)
    discovery=partial(train_cov,n)[0]
    cov=test_cov[0]
    minimum=float(np.linalg.eigvalsh(cov).min())
    assert minimum>-1e-11
    synchronous=corr(cov[:n,:n])
    reduced=cov[:n,:n]-np.outer(cov[:n,n],cov[:n,n])/cov[n,n]
    neutral=corr(reduced)
    pair_rows=[]
    for i,a in enumerate(universe):
        for j in range(i+1,n):
            pair_rows.append(dict(left=a,right=universe[j],same_day=synchronous[i,j],
                                  after_market=neutral[i,j]))
    labels=[(a,b) for b in universe for a in universe if a!=b]
    strongest=int(abs(discovery).argmax())
    leader=labels[strongest]
    info=dict(pre_n=int(past[:,0].sum()),test_n=int(test[:,0].sum()),min_eig=minimum,
             avg_same_day=float(np.mean([r['same_day'] for r in pair_rows])),
             max_same_day=max(pair_rows,key=lambda row:row['same_day']),
             discovery_top=dict(source=leader[0],target=leader[1],train=discovery[strongest],test=lag[0,strongest]),
             same_day_nearest={a:universe[int(np.argmax(synchronous[i]-2*np.eye(n)[i]))] for i,a in enumerate(universe)})
    # The ten stocks are ordered as five same-business pairs in design.json.
    if universe==STOCKS:
        info['matched_peers']=sum(info['same_day_nearest'][a]==universe[i^1] for i,a in enumerate(universe))
        info['business_pairs']=[dict(source=a,target=universe[i+1],rho=synchronous[i,i+1],net=neutral[i,i+1])
                               for i,a in enumerate(universe) if not i%2]
    return info,pair_rows,labels,discovery,lag


def run():
    dates,levels=read()
    groups={'sectors':study(dates,levels,SECTORS),'stocks':study(dates,levels,STOCKS)}
    samples=np.column_stack([g[4] for g in groups.values()])
    sd=samples[1:].std(0,ddof=1)
    maxima=np.max(np.abs(samples[1:]-samples[0])/sd,axis=1)
    q=float(np.quantile(maxima,.95,method='higher'))
    joint=[]
    contemporaneous=[]
    results={'maxT_critical':q}
    for name,(summary,co,labels,train,test) in groups.items():
        contemporaneous.extend([dict(group=name,**r) for r in co])
        group=[]
        for j,(a,b) in enumerate(labels):
            est=test[0,j]
            se=test[1:,j].std(ddof=1)
            adj=(1+sum(maxima>=abs(est)/se))/(len(maxima)+1)
            group.append(dict(group=name,source=a,target=b,training=train[j],test=est,se=se,
                simultaneous_low=est-q*se,simultaneous_high=est+q*se,adjusted_p=adj))
        summary['strongest_test']=max(group,key=lambda r:abs(r['test']))
        summary['simultaneous_exclusions']=sum(bool(r['simultaneous_low']>0 or r['simultaneous_high']<0) for r in group)
        summary['sign_matches']=sum(bool(r['training']*r['test']>0) for r in group)
        results[name]=summary
        joint.extend(group)
    write('same_day.csv',contemporaneous)
    write('lead_lag.csv',joint)
    save('links.json',results)
    for name in groups:
        print(name,results[name]['test_n'],results[name]['strongest_test'],results[name]['simultaneous_exclusions'])


if __name__=='__main__':run()
