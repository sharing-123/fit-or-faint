"""SPH tar.gz -> same 100 Hz format. Leads and units follow the dataset paper (float16 millivolt, 500 Hz)."""
import tarfile, io, h5py, numpy as np, pandas as pd
from scipy.signal import resample_poly
m = pd.read_csv('data/raw/sph/metadata.csv').set_index('ECG_ID'); X, R = [], []
with tarfile.open('data/raw/sph/records.tar.gz', 'r|gz') as t:
    for f in t:
        if not f.name.endswith('.h5'): continue
        k = f.name.split('/')[-1][:-3]
        x = h5py.File(io.BytesIO(t.extractfile(f).read()))['ecg'][()].astype(np.float32)
        y = resample_poly(np.nan_to_num(x), 1, 5, axis=1)[:, :1000]; z = np.zeros((12, 1000), np.float32); z[:, :y.shape[1]] = y
        r = m.loc[k]; X.append(np.clip(z * 1000, -32000, 32000).astype(np.int16)); R.append(dict(rec=k, n=y.shape[1], age=r.Age, sex=r.Sex, dx=r.AHA_Code, pid=r.Patient_ID))
np.save('data/ecg/part/sph_000.npy', np.stack(X)); pd.DataFrame(R).to_csv('data/ecg/part/sph_000.csv', index=False); print(len(R), 'DONE')
