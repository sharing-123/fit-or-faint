"""Single-lead strips: ventricular arrhythmia databases, and ECG around every seizure in SeizeIT2 (byte ranges only)."""
import re, io, os, json, time, numpy as np, pandas as pd, requests, wfdb
from concurrent.futures import ThreadPoolExecutor
S3='https://physionet-open.s3.amazonaws.com'; ON='https://s3.amazonaws.com/openneuro.org'
os.makedirs('data/strips',exist_ok=True); _s=requests.Session(); _s.mount('https://',requests.adapters.HTTPAdapter(pool_maxsize=40,max_retries=4))
class s:                                       # a plain session with patient retries
    @staticmethod
    def get(u,**k):
        for a in range(10):
            try:
                r=_s.get(u,**{'timeout':60,**k})
                if r.status_code<400: return r
            except requests.RequestException: pass
            time.sleep(2*(a+1))
        raise IOError(u)
def db(d):
    os.makedirs(f'data/strips/{d}',exist_ok=True)
    nz=d=='nstdb_ok'; B='https://physionet.org/files/nstdb/1.0.0' if nz else f'{S3}/{d}/1.0.0'
    for r in (['em','ma','bw'] if nz else s.get(f'{B}/RECORDS').text.split()):
        for e in (('hea','dat') if nz else ('hea','dat','atr')):
            f=f'data/strips/{d}/{r}.{e}'
            if not os.path.exists(f) or os.path.getsize(f)==0:
                c=s.get(f'{B}/{r}.{e}').content; open(f,'wb').write(c)
    print(d,len(os.listdir(f'data/strips/{d}')),flush=True)
with ThreadPoolExecutor(4) as ex: list(ex.map(db,['vfdb','cudb','mitdb','nstdb_ok']))
keys,tok=[], ''
while True:
    t=s.get(ON,params={'list-type':2,'prefix':'ds005873/sub-',**({'continuation-token':tok} if tok else {})}).text
    keys+=re.findall(r'<Key>([^<]*)</Key>',t); m=re.search(r'<NextContinuationToken>([^<]*)',t)
    if not m: break
    tok=m[1]
ev=[k for k in keys if k.endswith('_events.tsv')]; ks=set(keys); print('event files',len(ev),flush=True)
def E(k):
    d=pd.read_csv(io.StringIO(s.get(f'{ON}/{k}').text),sep='\t'); d['key']=k; return d
with ThreadPoolExecutor(20) as ex: ev=pd.concat(list(ex.map(E,ev)))
ev.to_csv('data/strips/seizeit2_events.csv',index=False); print(ev.eventType.value_counts().to_string(),flush=True)
sz=ev[ev.eventType.str.startswith('sz',na=False)].reset_index(drop=True)
def head(k):
    b=s.get(f'{ON}/{k}',headers={'Range':'bytes=0-8191'}).content
    ns=int(b[252:256]); g=lambda o,w:[b[256+ns*o+i*w:256+ns*o+(i+1)*w].decode('latin1').strip() for i in range(ns)]
    return dict(hb=int(b[184:192]),nr=int(b[236:244]),dur=float(b[244:252]),lab=g(0,16),pmin=g(104,8),pmax=g(112,8),dmin=g(120,8),dmax=g(128,8),n=[int(v) for v in g(216,8)],dim=g(96,8))
def seg(i):
    r=sz.loc[i]; k=r.key.replace('/eeg/','/ecg/').replace('_events.tsv','_ecg.edf')
    if k not in ks: return None
    try:
        h=head(k); a=max(0,r.onset-300); b=min(h['nr']*h['dur'],r.onset+r.duration+120); rs=sum(h['n'])*2
        r0,r1=int(a//h['dur']),int(np.ceil(b/h['dur']))
        d=s.get(f'{ON}/{k}',headers={'Range':f"bytes={h['hb']+r0*rs}-{h['hb']+r1*rs-1}"}).content
        x=np.frombuffer(d,'<i2'); x=x[:len(x)//(rs//2)*(rs//2)].reshape(-1,rs//2)[:,:h['n'][0]].ravel().astype(np.float32)
        sc=(float(h['pmax'][0])-float(h['pmin'][0]))/(float(h['dmax'][0])-float(h['dmin'][0]))
        return dict(i=i,x=x*sc,fs=h['n'][0]/h['dur'],on=r.onset-r0*h['dur'],dur=r.duration,sub=k.split('/')[1],typ=r.eventType,vig=r.vigilance,dim=h['dim'][0],lab=h['lab'][0])
    except Exception as e: return dict(err=str(e)[:80])
with ThreadPoolExecutor(10) as ex: o=[r for r in ex.map(seg,range(len(sz))) if r]
bad=[r for r in o if 'err' in r]; o=[r for r in o if 'err' not in r]
np.savez_compressed('data/strips/seizeit2_ictal.npz',meta=np.array([json.dumps({k:(float(v) if isinstance(v,(np.floating,float)) else str(v) if not isinstance(v,int) else v) for k,v in r.items() if k!='x'}) for r in o]),**{f"x{j}":r['x'] for j,r in enumerate(o)})
print('seizures',len(sz),'with ECG',len(o),'errors',len(bad),bad[:2],'subjects',len({r['sub'] for r in o}),o[0]['fs'],o[0]['dim'],o[0]['lab'],'DONE',flush=True)
