"""Construct an attainable ETF/fund law, imposing the daily noise equations exactly.

Each group reveals V first and flips a fair coin to reveal the fund next.
Given a group, V=(mean(U)-a)/b and the noise is centered by construction.
"""
import json
from fractions import Fraction as F

from panel import P, np, seven, save, read_pairs, raw, weights, box, envelope
from scipy.optimize import linprog


def columns(nodes,alpha,beta):
    x,d=np.array(nodes,dtype=float).T
    xm,xp=x-d,x+d
    um,up=-100*np.log1p(-xm/100),-100*np.log1p(-xp/100)
    u=(um+up)/2
    v=(u-alpha)/beta
    t=-100*np.expm1(-v/100)
    variance=((up-um)/2)**2
    return np.column_stack(((seven(xm)+seven(xp))/2,u,(um**2+up**2)/2,v,v*v,u*v,
            np.full_like(u,alpha),np.full_like(u,beta),variance,seven(t)))


def find_law(band,upper,coarse=False):
    # A feasible choice inside the box, not a forecast of the regression coefficients.
    a,b=[round(float(.075*lo+.925*hi),10) for lo,hi in band[12:14]]
    mesh=F(1,20) if coarse else F(1,100)
    grid={j*mesh for j in range(-int(4/mesh),int(3/mesh)+1)}
    spread=F(str(round(2*np.sqrt(band[14,1]),6))) if coarse else F(1,100)
    assert 0<spread<1
    lo,hi=band.T
    unit=np.maximum(abs(lo),abs(hi))
    scale=np.maximum(unit,1e-8)
    indices=[i for i in range(22) if i not in (12,13)]
    rounds=[]
    best=None
    for _ in range(4):
        nodes=sorted([(x,F(0)) for x in grid]+[(x,spread) for x in grid if x<=0])
        moments=columns(nodes,a,b).T
        mat=(moments/scale[:,None])[indices,:]
        tail=np.array([float(x>=2) for x,d in nodes])
        slack=2e-8
        result=linprog(-tail,A_ub=np.vstack((mat,-mat)),
            b_ub=np.r_[((hi/scale)-slack)[indices],((-lo/scale)-slack)[indices]],
            A_eq=np.ones((1,len(nodes))),b_eq=[1.],bounds=(0,None),method='highs-ds',
            options={'primal_feasibility_tolerance':1e-10,'dual_feasibility_tolerance':1e-10})
        info=dict(mesh=str(mesh),status=result.message)
        rounds.append(info)
        if not result.success:break
        active=np.flatnonzero(result.x>1e-12)
        integer_mass=[int(round(result.x[j]*10**14)) for j in active]
        mass=[F(z,sum(integer_mass)) for z in integer_mass]
        actual=moments[:,active]@np.asarray(mass,dtype=float)
        if np.min((actual-lo)/scale)<0 or np.min((hi-actual)/scale)<0:
            info['rejected']='Rounded mass crossed an endpoint'
            break
        rate=sum((w for j,w in zip(active,mass) if nodes[j][0]>=2),F(0))
        info['tail']=float(rate)
        assert float(rate)<=upper
        if best is None or rate>F(best['tail_exact']):
            groups=[dict(x=str(nodes[j][0]),spread=str(nodes[j][1]),mass=str(w)) for j,w in zip(active,mass)]
            best=dict(a=str(a),b=str(b),groups=groups,tail_exact=str(rate),gap_pp=100*(upper-float(rate)),
                      coordinates=actual.tolist())
        if coarse or mesh<=F(1,10000):break
        mesh/=10
        grid.update(nodes[j][0]+i*mesh for j in active for i in range(-14,15))
    if best is None: raise ValueError(str(rounds))
    best['rounds']=rounds
    return best


def run():
    bands=json.loads((P/'ranges.json').read_text())
    audit=json.loads((P/'sdp.json').read_text())
    out={}
    for key in ('original','latest'):
        out[key]={}
        for spec in ('joint','fixed'):
            case=audit[key][spec]
            cap=min(case[k]['upper'] for k in ('fund','log_upper'))
            witness=find_law(np.asarray(bands[key][spec]),cap)
            out[key][spec]=witness
            save('witnesses.json',out)
            print(key,spec,100*float(F(witness['tail_exact'])),100*cap,
                  'gap pp',witness['gap_pp'],'groups',len(witness['groups']),'v',witness['coordinates'][14])
    results=[]
    for r in json.loads((P/'rolling_certificates.json').read_text()):
        upper=min(r['joint']['upper'],r['projected']['upper'])
        law=find_law(np.array(r['band']),upper,coarse=True)
        results.append(dict(test=r['test'],**law))
    save('rolling_witnesses.json',results)
    print('Smallest attainable rolling tail pct',100*float(min(F(r['tail_exact']) for r in results)))
    sensitivity()


def sensitivity():
    from relaxation import Dual,PairedPSD
    dates,x,t=read_pairs()
    i=list(dates).index('2026-11-23')+1
    f=raw(x[i-49:i],t[i-49:i])
    psd,dual=PairedPSD(),Dual(True)
    records=[]
    for block,seed in [(3,245741),(8,245741),(5,245742)]:
        _,_,q,band,_,_=box(f,weights(block=block,seed=seed))
        band=envelope(band)
        cert=dual.upper(band)
        law=find_law(band,cert['upper'])
        records.append(dict(block=block,seed=seed,critical=q,band=band.tolist(),
                            psd=psd.solve(band,True),certificate=cert,witness=law))
    save('sensitivity.json',records)


if __name__=='__main__':run()
