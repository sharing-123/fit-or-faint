"""python src/check_eeg.py   Checks added after the test sets were opened. They reuse the saved scores and never run the models.
near_only: seizure windows against windows of the same stretch only. line_length: the same AUROC from one simple feature."""
import sys, json, numpy as np; sys.path.insert(0,'src')
from sklearn.metrics import roc_auc_score as A
from train_eeg import load, windows
import glob
out={}
for c in ('siena', 'chb', 'internal', 'helsinki'):
    d=np.load(f'data/runs/eeg_scores_{c}.npz'); M=json.loads(str(d['meta'])); by={}; Q={}
    sm=lambda z:np.convolve(np.pad(z,10,mode='edge'),np.ones(21)/21,'valid')
    for i,m in enumerate(M): by.setdefault(m['p'],[]).append((i,m))
    y,z,ll,k,p=[],[],[],[],[]
    for n,L in by.items():
        for (i,m),(x,sz,kk,u) in zip(L,load(n)):
            assert kk==m['k'] and u==m['u']
            ov=windows(x.shape[2],sz,200)[1]; g=(ov>=.5)|(ov==0); s=sm(d[f'z{i}'])
            w=np.abs(np.diff(x,axis=2)); cs=np.concatenate([np.zeros((*w.shape[:2],1)),np.cumsum(w,2)],2); st=np.arange(len(s))*200; e=np.minimum(st+999,w.shape[2]); b=sm(np.log(np.nanmean(cs[:,:,e]-cs[:,:,st],(0,1))+1e-3))
            y.append(ov[g]>=.5); z.append(s[g]); ll.append(b[g]); k+=[kk]*g.sum(); p+=[n]*g.sum()
    y,z,ll=map(np.concatenate,(y,z,ll)); k=np.array(k); q=k!='bg'
    out[c]=dict(all=round(A(y,z),4),near_only=round(A(y[q],z[q]),4),line_length=round(A(y,ll),4),line_length_near=round(A(y[q],ll[q]),4),near_hours=round(float(q.sum()*2/3600),1)); print(c,out[c],flush=True)

json.dump(out,open('results/eeg_checks.json','w'),indent=1)
