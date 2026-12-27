"""Everything the page shows, built from results/ and from openly licensed recordings. No number is typed by hand."""
import sys, json, base64, os, numpy as np, pandas as pd; sys.path.insert(0, 'src')
from labels import load, HEADS, PRIMARY
J = lambda f: json.load(open(f'results/{f}.json')) if os.path.exists(f'results/{f}.json') else None
ext = {k: J(f'external_{k}_v2') for k in ('code15b', 'cpsc', 'georgia', 'sph')}; v1 = {k: J('external_' + k) for k in ('sph', 'georgia', 'code15', 'code15b')}   # version 2 is what the page runs; version 1 is kept for the record
def motor(t):
    """Caught and total, for seizures with and without movement; unclassified focal seizures are left out."""
    s = lambda f: [sum(v[i] for k, v in t.items() if f(k)) for i in (0, 1)]; return dict(moving=s(lambda k: '_m' in k or k.endswith('f2b')), still=s(lambda k: k.endswith('_um') or '_nm' in k))
def eeg():
    """The EEG reader, only once both outside hospitals have been scored."""
    S = {k: J('eeg_' + k) for k in ('internal', 'siena', 'chb', 'helsinki')}
    if not (S['siena'] and S['chb']): return {}
    from train_eeg import split; Z, Q = J('frozen_eeg'), {k: J(f) for k, f in (('nets', 'eeg_placebo'), ('trees', 'eeg_placebo_trees'))}; return dict(eeg=dict(**{k: v for k, v in S.items() if v}, frozen_at=Z['frozen_at'], limit=Z['limit'], networks=sum(f.endswith('.pt') for f in Z['files']), trees=sum(f.endswith('.txt') for f in Z['files']), explain=J('eeg_explain'), checks=J('eeg_checks'), motor=motor(S['internal']['by_type']), heart=J('seizure_ecg'), tune={k: Z['tune'][k] for k in ('auc', 'auc_ci', 'caught', 'false_per_hour')}, people={k: len(v) for k, v in split().items()}, trusted=all(S[k]['auc_ci'][0] >= .7 for k in ('siena', 'chb')), placebo={k: dict(n=len(v['auc']), mean=v['mean'], lo=min(v['auc']), hi=max(v['auc'])) for k, v in Q.items() if v}))
for k in ext: ext[k]['look'] = 1 if k in ('code15b', 'cpsc') else 2
NAME = dict(code15b='Minas Gerais, Brazil', cpsc='11 hospitals, China', georgia='Georgia, USA', sph='Shandong, China'); CN = ['High-grade AV block', 'First-degree block', 'Bundle branch block', 'Pre-excitation', 'Long QT', 'Ventricular beats', 'Atrial arrhythmia', 'Paced rhythm']
X, Y, m = load('sph'); r = np.random.RandomState(2026); b64 = lambda a: base64.b64encode(np.clip(a, -32000, 32000).astype('<i2').tobytes()).decode()
want = [('avb_high', 'Heart block, second or third degree', 'Blok jantung derajat dua atau tiga'), ('preexc', 'Ventricular pre-excitation', 'Pre-eksitasi ventrikel'), ('long_qt', 'Long QT interval', 'Interval QT panjang'), ('atrial_arr', 'Atrial fibrillation or flutter', 'Fibrilasi atau flutter atrium'), ('bbb', 'Bundle branch block', 'Blok cabang berkas'), ('ventricular', 'Ventricular premature beats', 'Denyut ventrikel prematur'), (None, 'Normal ECG', 'EKG normal')]
A = []
for h, en, idn in want:
    k = np.where((Y[:, HEADS.index(h)] == 1) & (Y[:, PRIMARY].sum(1) == 1) if h else m.dx.astype(str) == '1')[0]; i = int(r.choice(k)); A.append(dict(en=en, id=idn, leads=list(range(12)), d=b64(X[i]), src=f'Shandong Provincial Hospital, record {m.rec[i]}, CC0. The label is the cardiologist\'s.'))
A = [A[i] for i in (3, 4, 5, 0, 2, 1, 6)]      # clearest first; the recordings themselves were drawn at random
twelve = X[int(r.choice(np.where(m.dx.astype(str) == '1')[0]))]
from part_b import cardiac, r100, hp
CX, CY, CP = cardiac('cudb'); D = []; k = int(r.choice(np.where(CY == 1)[0])); D.append(dict(en='Ventricular fibrillation or flutter', id='Fibrilasi atau flutter ventrikel', leads=[1], d=b64(CX[k] * 1000), src=f'Creighton University database, record {CP[k][-3:]}, ODC-By.'))
s = np.load('data/strips/seizeit2_ictal.npz'); M = [json.loads(q) for q in s['meta']]; pick = lambda t: int(r.choice([j for j, q in enumerate(M) if t in q['typ']]))
for t, en, idn in (('f2b', 'Focal to bilateral tonic-clonic seizure', 'Kejang fokal menjadi tonik-klonik bilateral'), ('hyperkinetic', 'Hyperkinetic seizure', 'Kejang hiperkinetik')):
    j = pick(t); q = M[j]; x = hp(r100(s[f'x{j}'], float(q['fs']))); o = int((float(q['on']) + float(q['dur']) / 2) * 100); w = x[o:o+1000]; D.append(dict(en=en, id=idn, leads=[1], d=b64(w * (1000 if np.abs(w).max() < 30 else 1)), src=f'SeizeIT2, {q["sub"]}, CC0. Middle of the seizure.'))
k = int(r.choice(np.where(CY == 0)[0])); D.append(dict(en='Before the ventricular rhythm', id='Sebelum irama ventrikel', leads=[1], d=b64(CX[k] * 1000), src=f'Creighton University database, record {CP[k][-3:]}, ODC-By.'))
json.dump(dict(after=A, during=D), open('docs/app/samples.json', 'w'))
H = pd.read_csv('data/runs/seizure_hr.csv'); sc = pd.read_csv('data/runs/seizeit2_scores.csv') if os.path.exists('data/runs/seizeit2_scores.csv') else None
al = dict(zip(sc[sc.tag == 'ictal'].j, sc[sc.tag == 'ictal'].run)) if sc is not None else {}
T = {'f2b': 'Focal to bilateral tonic-clonic', 'hyperkinetic': 'Hyperkinetic', 'automatisms': 'With automatisms', 'tonic': 'Tonic', '_nm': 'Without motor signs'}; types = list(T.values()) + ['Other seizure']; ty = lambda t: next((i for i, k in enumerate(T) if k in t), len(T)); ok = H.dropna()
int_ = J('internal_v2'); part = dict(dev=J('part_b_dev'), ext=J('part_b_external')); rise = ok.peak - ok.before
json.dump(dict(twelve=dict(names=['I','II','III','aVR','aVL','aVF','V1','V2','V3','V4','V5','V6'], mv=(twelve / 1000).round(3).tolist()),
  sets=[dict(name='Germany', n=len(load('ptbxl')[1]), open=1), dict(name='China', n=len(load('chapman')[1]), open=1)] + [dict(name=dict(georgia='USA', sph='Shandong', code15b='Brazil', cpsc='China, 11')[k], n=v['n'], open=0) for k, v in ext.items()],
  external=[dict(id=k, name=NAME[k], auc=v['res']['12']['red_flag']['auc']) for k, v in ext.items()], ext=ext, v1={k: dict(n=v['n'], res={m: dict(red_flag=v['res'][m]['red_flag']) for m in v['res']}) for k, v in v1.items()}, again=J('external_code15_v2')['res']['12']['red_flag'], why=J('why_v1'), block=(lambda b: {q: b['sph'][q] + b['georgia'][q] for q in ('n', 'named', 'alarm')})(J('heart_block')), internal=int_, part_b=part, frozen=dict(at=J('frozen_v2')['frozen_at']), paper=J('paper_v2'), beat=J('brain_to_heart'), local=J('local_limit'), **eeg(), placebo=dict(each=J('placebo')['each'] + J('placebo_v2')['each']),
  causes=[dict(name=CN[j], auc={k: v['res']['12'][HEADS[j]]['auc'] for k, v in ext.items() if 'auc' in v['res']['12'].get(HEADS[j], {})}) for j in range(8)], types=types,
  hr=dict(seizures=len(H), patients=int(H['sub'].nunique()), readable=len(ok), before=float(ok.before.median()), peak=float(ok.peak.median()), rise=float(rise.median()), rise10=float((rise >= 10).mean())),
  seizures=[[round(a, 1), round(b, 1), int(al.get(j, 0)), ty(t)] for j, a, b, t in zip(ok.j, ok.before, ok.peak, ok.typ)]), open('docs/evidence.json', 'w')); print('evidence', os.path.getsize('docs/evidence.json') // 1000, 'kB, samples', os.path.getsize('docs/app/samples.json') // 1000, 'kB')
