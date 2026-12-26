"""python src/prep_code15.py code15 p17.zip | code15b p0.zip. One exam per patient, 400 Hz, zero padding trimmed. Labels available: 1dAVb, RBBB, LBBB, AF."""
import zipfile, io, sys, h5py, numpy as np, pandas as pd
from scipy.signal import resample_poly
m = pd.read_csv('data/raw/code15/exams.csv'); X, R = [], []; seen = set(pd.read_csv('data/ecg/part/code15_000.csv').pid) if sys.argv[1] == 'code15b' else set()
for z in sys.argv[2:]:
    with zipfile.ZipFile(z) as q:
        n = [f for f in q.namelist() if f.endswith('.hdf5')][0]; q.extract(n, 'data/raw/code15')
    h = h5py.File('data/raw/code15/' + n); ids = h['exam_id'][()]; T = h['tracings']; mm = m[m.exam_id.isin(ids) & ~m.patient_id.isin(seen)].sort_values('exam_id').drop_duplicates('patient_id').set_index('exam_id')
    for i in range(0, len(ids), 1000):
        B = T[i:i+1000]
        for e, x in zip(ids[i:i+1000], B):
            if e not in mm.index: continue
            x = x.T.astype(np.float32); on = np.where(np.abs(x).max(0) > 0)[0]
            if len(on) < 2000: continue
            y = resample_poly(x[:, on[0]:on[-1]+1], 1, 4, axis=1)[:, :1000]; w = np.zeros((12, 1000), np.float32); w[:, :y.shape[1]] = y; r = mm.loc[e]
            X.append(np.clip(w * 1000, -32000, 32000).astype(np.int16)); R.append(dict(rec=str(e), n=y.shape[1], age=r.age, sex='M' if r.is_male else 'F', pid=r.patient_id, avb=int(r['1dAVb']), bbb=int(r.RBBB or r.LBBB), af=int(r.AF)))
np.save(f'data/ecg/part/{sys.argv[1]}_000.npy', np.stack(X)); pd.DataFrame(R).to_csv(f'data/ecg/part/{sys.argv[1]}_000.csv', index=False); d = pd.DataFrame(R); print(len(d), d[['avb', 'bbb', 'af']].sum().to_dict(), 'median abs mV', np.median(np.abs(np.stack(X[:500]))) / 1000, 'DONE')
