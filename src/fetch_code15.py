"""python src/fetch_code15.py 0   downloads one CODE-15% part from Zenodo in pieces, resumes, and checks the published md5."""
import sys, os, time, hashlib, requests
from concurrent.futures import ThreadPoolExecutor
k = f'exams_part{sys.argv[1]}.zip'; o = f'data/raw/code15/p{sys.argv[1]}.zip'; C = 8 << 20
f = next(q for q in requests.get('https://zenodo.org/api/records/4916206', timeout=60).json()['files'] if q['key'] == k); N = f['size']; D = o + '.done'
done = set(map(int, open(D).read().split())) if os.path.exists(D) else set()
if not os.path.exists(o): open(o, 'wb').truncate(N)
def one(i):
    a, b = i * C, min(N, (i + 1) * C) - 1
    for t in range(40):
        try:
            r = requests.get(f"https://zenodo.org/records/4916206/files/{k}?download=1", headers={'Range': f'bytes={a}-{b}'}, timeout=120)
            if r.status_code == 206 and len(r.content) == b - a + 1:
                with open(o, 'r+b') as h: h.seek(a); h.write(r.content)
                with open(D, 'a') as h: h.write(f'{i}\n')
                return
        except requests.RequestException: pass
        time.sleep(min(60, 3 * (t + 1)))
    raise SystemExit(f'piece {i} failed')
t0 = time.time(); J = [i for i in range((N + C - 1) // C) if i not in done]
with ThreadPoolExecutor(6) as ex:
    for n, _ in enumerate(ex.map(one, J), 1):
        if n % 10 == 0: print(n, 'of', len(J), round(time.time() - t0), 's', flush=True)
h = hashlib.md5(); fh = open(o, 'rb')
while b := fh.read(1 << 24): h.update(b)
print('md5 ok DONE' if 'md5:' + h.hexdigest() == f['checksum'] else 'md5 WRONG', flush=True)
