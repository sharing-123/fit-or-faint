"""One label scheme for four databases. Heads follow the red-flag list in NICE CG109 1.1.2.2-1.1.2.3."""
import ast, glob, numpy as np, pandas as pd
HEADS = ['avb_high','avb_first','bbb','preexc','long_qt','ventricular','atrial_arr','paced','hypertrophy','infarct_q','t_inversion']
PRIMARY = list(range(8))
SNOMED = {
 'avb_high': '195042002 54016002 28189009 27885002 426183003 284941000119107',
 'avb_first': '270492004 164947007',
 'bbb': '164909002 733534002 59118001 713427006',
 'preexc': '195060002 74390002',
 'long_qt': '111975006',
 'ventricular': '427172004 17338001 164884008 11157007 251180001 251182009 164895002 164896001 75532003 111288001 81898007 425856008 13640000',
 'atrial_arr': '164889003 164890007 426761007 713422000 233896004 233897008 195080001 426749004 195101003',
 'paced': '10370003 251266004 251268003 251267000',
 'hypertrophy': '164873001 89792004 55827005 446813000 67741000119109',
 'infarct_q': '164865005 164917005 57054005 164861001x 425419005x 413444003x',
 't_inversion': '59931005'}
SNOMED['atrial_arr'] = SNOMED['atrial_arr'].replace(' 195101003', '')     # wandering pacemaker is benign
S = {h: {c for c in v.split() if c.isdigit()} for h, v in SNOMED.items()}
SCP = {'avb_high': '2AVB 3AVB', 'avb_first': '1AVB LPR', 'bbb': 'CLBBB CRBBB', 'preexc': 'WPW', 'long_qt': 'LNGQT',
 'ventricular': 'PVC BIGU TRIGU', 'atrial_arr': 'AFIB AFLT SVTAC PSVT', 'paced': 'PACE', 'hypertrophy': 'LVH RVH SEHYP',
 'infarct_q': 'AMI IMI ASMI ALMI ILMI LMI IPLMI IPMI PMI QWAVE', 't_inversion': 'INVT'}
SPH = {'avb_high': {83,84,85,86,87,88}, 'avb_first': {82}, 'bbb': {104,106}, 'preexc': {108}, 'long_qt': {148}, 'ventricular': {60},
 'atrial_arr': {50,51}, 'hypertrophy': {142,143}, 'infarct_q': {160,161,165,166}}   # no code for paced; 147+367 = T inversion

def snomed(dx):
    c = set(str(dx).replace(' ', '').split(',')); return [int(bool(c & S[h])) for h in HEADS]
def scp(d):
    d = ast.literal_eval(d); return [int(any(k in d for k in SCP[h].split())) for h in HEADS]
def sph(code):
    y = np.zeros(11, int)
    for st in str(code).split(';'):
        p = [int(v) for v in st.split('+') if v.strip().isdigit()]
        for j, h in enumerate(HEADS):
            if p and p[0] in SPH.get(h, ()): y[j] = 1
        if p and p[0] in (147, 146) and 367 in p: y[10] = 1
    return y.tolist()

def load(name):
    """returns X (n,12,1000) int16 microvolt, Y (n,11), meta"""
    f = sorted(glob.glob(f'data/ecg/part/{name}_*.csv')); m = pd.concat([pd.read_csv(x, dtype={'rec': str}) for x in f], ignore_index=True)
    X = np.concatenate([np.load(x[:-4] + '.npy') for x in f])
    if name == 'ptbxl':
        db = pd.read_csv('data/ecg/ptbxl_db.csv'); db['rec'] = db.filename_lr.str.split('/').str[-1]
        m = m.merge(db[['rec','patient_id','strat_fold','scp_codes','age','sex']].rename(columns={'age':'a','sex':'s'}), on='rec', how='left')
        m['age'] = m.a; m['sex'] = m.s.map({0:'M', 1:'F'}); Y = np.array([scp(v) for v in m.scp_codes])
    else:
        m['patient_id'] = m.rec if 'pid' not in m else m.pid
        if name.startswith('code15'): Y = np.zeros((len(m), 11), int); Y[:, 1], Y[:, 2], Y[:, 6] = m.avb, m.bbb, m.af
        else: Y = np.array([sph(v) for v in m.dx]) if name == 'sph' else np.array([snomed(v) for v in m.dx])
        m['age'] = pd.to_numeric(m.age, errors='coerce'); m['sex'] = m.sex.astype(str).str[0].str.upper()
    ok = (X.astype(np.int32).std(2) > 0).sum(1) >= 10
    return X[ok], Y[ok].astype(np.float32), m[ok].reset_index(drop=True)
