"""POST /api/read   {"fs": 500, "mode": "after" | "during", "leads": {"I": [mV...], "II": [...]}}   Nothing is stored."""
import json, sys, time
from http.server import BaseHTTPRequestHandler
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
import fit_or_faint as ff
NOTE = "Research prototype, not a medical device. Not tested in patients with a first seizure."
LIMIT = 4_000_000


def answer(q):
    if not isinstance(q, dict) or not isinstance(q.get("leads"), dict) or not q["leads"]:
        raise ValueError('Send {"fs": 500, "leads": {"II": [millivolts, ...]}}.')
    fs, mode, L = float(q.get("fs", 500)), q.get("mode", "after"), {}
    if not 50 <= fs <= 5000:
        raise ValueError("fs must lie between 50 and 5000 samples a second.")
    if mode not in ("after", "during"):
        raise ValueError('mode is "after" or "during".')
    for k, v in q["leads"].items():
        if k not in ff.LEADS:
            raise ValueError("Unknown lead. Use " + ", ".join(ff.LEADS) + ".")
        x = np.asarray(v, np.float32)
        if x.ndim != 1 or not np.isfinite(x).all():
            raise ValueError(f"Lead {k} must be a list of finite numbers.")
        if len(x) / fs < 5:
            raise ValueError(f"Lead {k} is shorter than five seconds.")
        L[k] = x
    top = max(float(np.abs(x - np.median(x)).max()) for x in L.values())
    if top > 60:
        raise ValueError("Values look like microvolts. Send millivolts.")
    if top < .01:
        raise ValueError("The trace is flat.")
    t = time.time()
    if mode == "during":
        r = dict(ventricular_rhythm=ff.strip(L.get("II", next(iter(L.values()))), fs))
    else:
        if len(L) < 10 and not {"I", "II"} & set(L):
            raise ValueError("Lead I or lead II is needed.")
        f = ff.read(L, fs)
        r = dict(red_flag=f["Any rhythm red flag"]["flag"], findings=f)
    return dict(mode=mode, leads=len(L), **r, milliseconds=round((time.time() - t) * 1000), note=NOTE)


class handler(BaseHTTPRequestHandler):
    def out(self, code, body):
        b = json.dumps(body).encode()
        self.send_response(code)
        for k, v in (("Content-Type", "application/json"), ("Access-Control-Allow-Origin", "*"), ("Access-Control-Allow-Headers", "Content-Type"), ("Access-Control-Allow-Methods", "GET, POST, OPTIONS"), ("Cache-Control", "no-store"), ("Content-Length", str(len(b)))):
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(b)

    def do_OPTIONS(self):
        self.out(200, {})

    def do_GET(self):
        self.out(200, dict(ok=True, use='POST {"fs": 500, "mode": "after", "leads": {"II": [millivolts]}}', leads=ff.LEADS, findings=ff.FINDINGS, stored="nothing", note=NOTE))

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        if not 0 < n <= LIMIT:
            return self.out(413, dict(error="Send between 1 byte and 4 MB of JSON."))
        try:
            self.out(200, answer(json.loads(self.rfile.read(n))))
        except (ValueError, TypeError, KeyError) as e:
            self.out(400, dict(error=str(e)[:200]))

    def log_message(self, *a):
        pass
