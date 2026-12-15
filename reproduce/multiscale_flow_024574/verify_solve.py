"""Independent ridge calculation in the row kernel. Does not import moments or the production solvers."""
from common import P,np,save,write
from assemble import read_panel,SECTORS,MARKET,D,EQUITIES
from verify_clock import SETS
from fractions import Fraction
import csv,json

def z(x,n):
    w=x[:n]
    mu=w.sum(axis=0)/n
    sigma=np.sqrt(((w-mu)**2).sum(0)/n)
    return (x-mu)/np.where(sigma>1e-12,sigma,1)

def dual(x,y,n,lam=1.):
    # Solve a problem indexed by training examples, not by polynomial columns.
    mu=y.mean(0)
    K=x[:n]@x[:n].T
    K+=lam*n*np.eye(n)
    return mu+(x[n:]@x[:n].T)@np.linalg.solve(K,y-mu)

def primitives(p,codes,ix,q):
    level=np.stack([p[k] for k in codes],axis=1)
    ss=[];vv=[];ff=[]
    for h in (1,5,20):
        a=100*(level[ix]-level[ix-h])/level[ix-h]
        for j,k in enumerate(codes):
            if k in SECTORS:a[:,j]-=a[:,-1]
        sequence=level[ix[:,None]+np.arange(-h,1)]
        dr=np.diff(sequence,axis=1)/sequence[:,:-1]
        ss.append(a)
        vv.append(100*np.sqrt((dr**2).sum(1)/h))
        ff.append(q[ix[:,None]-np.arange(1,h+1)].mean(1))
    return np.stack(ss,axis=-1),np.stack(vv,axis=-1),np.column_stack(ff)

def polys(s,v,f,n):
    def flat(x):return x.reshape(len(x),-1)
    a,b,c=flat(s),flat(v),np.tile(f,s.shape[1])
    return [a,b,f,z(a*b,n),z(a*c,n),z(b*c,n),z(a*b*c,n)]

def basis_predictions(parts,flow,y,n):
    X=np.hstack(parts)
    a=np.hstack(parts[:6])
    # Quadratic X against the degree-two response block. Back out Y by a row-wise projection.
    Y=np.column_stack((y,(y-y.mean())[:,None]*flow[:n]))
    est=dual(a,Y,n)
    scalar=(est[:,0]-y.mean()+(est[:,1:]*flow[n:]).sum(1))/(1+np.sum(flow[n:]**2,axis=1))
    return dict(rv=dual(np.hstack(parts[:2]),y,n),linear=dual(np.hstack(parts[:3]),y,n),
        mix3=est[:,0],mix4=dual(X,y,n),fourth=y.mean()+scalar,
        no_flow=dual(np.hstack([parts[0],parts[1],parts[3]]),y,n))

def verify(d,p,share,sample,tag,h):
    name=f'{sample}_{tag}_{h}'
    with np.load(P/(name+'.npz')) as inp:base=dict(inp)
    for kind in ['lift','diagnostics','rank']:
        if (P/(name+'_'+kind+'.npz')).exists():
            with np.load(P/(name+'_'+kind+'.npz')) as a:base.update(dict(a))
    with (P/(name+'_clock.csv')).open() as fp:clocks=list(csv.DictReader(fp))
    fund=sample=='fund'
    # Complete coverage for fund. Five spread-out fits per security for large stock panels.
    subset=range(len(clocks)) if fund else np.linspace(0,len(clocks)-1,5,dtype=int)
    lam={}
    if 'df_matched' in base:
        with (P/(name+'_df.csv')).open() as df:
            lam={(r['fit'],r['code']):float(r['matched_lambda']) for r in csv.DictReader(df)}
    count=0
    err={}
    audit={}
    for position in subset:
        c=clocks[position]
        train=np.array([int(x) for x in c['train_indices'].split()])
        test=np.searchsorted(d,c['signals'].split('|'))
        ix=np.r_[train,test]
        n=len(train)
        for j,code in enumerate(SETS[sample]):
            codes=[code]+(['159221'] if fund else [])+SECTORS+[MARKET]
            q=share if tag=='units' else p['f_'+('159221' if fund else code)]
            prim=primitives(p,codes,ix,q)
            s,v,f=[z(x,n) for x in prim]
            y=100*(p[code][train+h]-p[code][train])/p[code][train]
            parts=polys(s,v,f,n)
            est=basis_predictions(parts,f,y,n)
            if 'mix4_home' in base:
                keep=[j0 for j0,x in enumerate(codes) if x not in SECTORS]
                smaller=polys(s[:,keep],v[:,keep],f,n)
                alt=basis_predictions(smaller,f,y,n)
                for k in ['rv','linear','mix3','mix4']:est[k+'_home']=alt[k]
                est['df_matched']=dual(np.hstack(parts),y,n,lam[c['fit'],code])
            if 'rank_mix4' in base:
                # Slow, literal training CDF with exact mid-rank ties, use identical order in rolling means.
                raw=np.stack([q[ix[:,None]+np.arange(-h0,0)].sum(1)/h0 for h0 in (1,5,20)],axis=1)
                ranks=np.empty_like(raw)
                for w in range(3):
                    delta=raw[:,None,w]-raw[None,:n,w]
                    ranks[:,w]=np.sign(delta).sum(1)/n
                rr=z(ranks,n)
                out=basis_predictions(polys(s,v,rr,n),rr,y,n)
                for k in ['linear','mix3','mix4','fourth']:est['rank_'+k]=out[k]
            if 'shares_mix4' in base:
                other=z(primitives(p,codes,ix,share)[2],n)
                extra=polys(s,v,other,n)
                pred=basis_predictions(extra,other,y,n)
                joint=[np.hstack((a,b)) if i in [2,4,5,6] else a for i,(a,b) in enumerate(zip(parts,extra))]
                both=basis_predictions(joint,joint[2],y,n)
                for k in ['linear','mix3','mix4','fourth']:
                    est['shares_'+k]=pred[k]
                    est['both_'+k]=both[k]
            for k,r in est.items():
                if k not in base:continue
                delta=float(np.max(abs(r-base[k][test,j])))
                assert np.isfinite(delta) and delta<1e-8,(name,k,c['fit'],code,delta)
                count+=len(r)
                err[k]=max(err.get(k,0.),delta)
            if j==0 and position==len(clocks)-1 and tag=='strict' and h==5:
                raw=np.column_stack((np.ones(n),np.hstack(parts)[:n],y-y.mean()))
                gram=np.load(P/(name+'_gram.npy'))
                diff=float(abs(raw.T@raw/n-gram).max())
                assert diff<1e-8
                # Undo standardization and reconstruct EY_c SV and EY_c SVF from a single Gram entry each.
                prod2=s[:n,:,0]*v[:n,:,0]
                prod3=prod2*f[:n,0,None]
                for key,x,offset in [('third',prod2,3),('fourth',prod3,6)]:
                    cols=1+sum(m.shape[1] for m in parts[:offset])+3*np.arange(len(codes))
                    from_gram=gram[cols,-1]*np.std(x,axis=0)
                    truth=(x*(y-y.mean())[:,None]).mean(0)
                    audit[key]=float(np.max(abs(from_gram-truth)))
                assert max(audit.values())<1e-8
                audit.update(dimension=len(gram),gram_error=diff,minimum_eigen=float(np.linalg.eigvalsh(gram).min()))
    return dict(n0=len(clocks),n_checked=len(subset),assets=len(SETS[sample]),scalar_predictions=count,max_abs_pp=max(err.values()),
            max_by_model=err,gram=audit)

def run():
    d,p=read_panel()
    with (P/'szse_units.csv').open() as f:units={r['date']:int(r['units_rounded']) for r in csv.DictReader(f)}
    # Reconstruct with the same float convention for ties in the rank transformation.
    size=np.array([units.get(day,np.nan) for day in d],float)
    share=np.r_[np.nan,100*(size[1:]/size[:-1]-1)]
    results={}
    for sample in SETS:
        for tag in (['strict','units'] if sample=='fund' else ['strict']):
            for h in ([1,5,10,20] if sample=='fund' else [5]):
                a=verify(d,p,share,sample,tag,h)
                results[f'{sample}_{tag}_{h}']=a
                print(sample,tag,h,a['scalar_predictions'],a['max_abs_pp'],flush=True)
    save('dual_check.json',dict(total=sum(r['scalar_predictions'] for r in results.values()),
         max_abs_pp=max(r['max_abs_pp'] for r in results.values()),panels=results))
if __name__=='__main__':run()
