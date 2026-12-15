"""Check whether the small-sample joint-coverage failure persists at B=4000."""
import importlib
import numpy as np
from stat_utils import bootstrap_moments, boxes_from_boot, horizon
st=importlib.import_module('04_statistics')

def run():
    M=200;B=4000;out=[]
    for i,s in enumerate(('iid_normal','ar1_phi04','iid_rare_volatility')):
        truth={h:st.truth(s,h) for h in (1,5)};rng=np.random.default_rng(739048+i)
        success={'marginal8':0,'joint8_max975':0,'joint8_bonf975':0,'h1_max95':0,'h5_max95':0}
        for j in range(M):
            log=st.simulated_logs(s,rng);ma=[];jo=[];bo=[]
            for h in (1,5):
                x=horizon(log,h,st.SCALE[h]);c,b=bootstrap_moments(x,st.BLOCK[h],B,rng)
                a=boxes_from_boot(c,b,.05);z=boxes_from_boot(c,b,.025)
                def covers(box):return bool(((truth[h]>=box[:,0])&(truth[h]<=box[:,1])).all())
                ma.append(covers(a['marginal']));jo.append(covers(z['simultaneous']));bo.append(covers(z['bonferroni']))
                success[f'h{h}_max95']+=covers(a['simultaneous'])
            success['marginal8']+=all(ma);success['joint8_max975']+=all(jo);success['joint8_bonf975']+=all(bo)
        row={'scenario':s,'outer_trials':M,'B':B,'b1':5,'b5':10,**{k:v/M for k,v in success.items()}}
        out.append(row);st.csv_out('07_coverage_B4000.csv',out);print(row,flush=True)

if __name__=='__main__':run()
