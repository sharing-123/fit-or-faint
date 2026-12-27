"""Runs in CI with numpy and Node only: the Python package, the browser code and the published numbers must agree."""
import json, re, subprocess, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "api")]
import fit_or_faint as ff
import read as api
JS = """import fs from 'fs'; import { unpack, run } from './docs/app/net.js'; import { tensor, stripTensor } from './docs/app/signal.js'; import { pack, unpackTrace } from './docs/app/share.js';
const buf = f => { const b = fs.readFileSync(f); return b.buffer.slice(b.byteOffset, b.byteOffset + b.length); }, A = unpack(buf('docs/app/attack-after.bin')), B = unpack(buf('docs/app/attack-during.bin')), S = JSON.parse(fs.readFileSync('docs/app/samples.json')), o = { after: [], during: [], seal: 0 };
for (const k of ['after', 'during']) for (const s of S[k]) { const v = new Int16Array(Uint8Array.from(Buffer.from(s.d, 'base64')).buffer), n = v.length / s.leads.length, L = Array(12).fill(null); s.leads.forEach((q, j) => L[q] = Float32Array.from(v.subarray(j * n, (j + 1) * n), x => x / 1000));
  o[k].push([...run(k === 'after' ? A : B, k === 'after' ? tensor(L) : stripTensor(L[1])).z]); const U = unpackTrace(pack(L, k)); L.forEach((l, i) => l && l.forEach((x, t) => o.seal = Math.max(o.seal, Math.abs(x - U.L[i][t])))); }
console.log(JSON.stringify(o));"""


def test_browser_and_python_agree():
    js = json.loads(subprocess.run(["node", "--input-type=module", "-e", JS], cwd=ROOT, capture_output=True, text=True, check=True).stdout)
    m, s = ff._load("attack-after.bin"), ff.samples()
    for (name, leads, _), z in zip(s["after"], js["after"], strict=True):
        assert np.abs(np.mean([ff._net(n, ff._input(leads, 100)) for n in m["nets"]], 0) - z).max() < 5e-3, name
    th = ff._load("attack-during.bin")["th"]
    for (name, leads, _), z in zip(s["during"], js["during"], strict=True):
        assert ff.strip(leads["II"], 100) == (z[0] > th), name
    assert js["seal"] < .003


def test_clinic_mode():
    assert "clinic ok" in subprocess.run(["node", "tests/clinic.mjs"], cwd=ROOT, capture_output=True, text=True, check=True).stdout


def test_api_answers_and_refuses():
    _, leads, _ = ff.samples()["after"][0]
    q = dict(fs=100, leads={k: v.tolist() for k, v in leads.items()})
    assert set(api.answer(q)["findings"]) == set(ff.FINDINGS)
    for bad in ([], {}, dict(leads={"X": [1]}), dict(leads={"II": [0] * 5000}), dict(leads={"II": [float("nan")] * 5000}), dict(q, fs=1), dict(q, mode="z"), dict(fs=100, leads={"V1": q["leads"]["V1"]})):
        try:
            api.answer(bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted {str(bad)[:60]}")


def test_page_and_readme_match_results():
    E = json.loads((ROOT / "docs/evidence.json").read_text())
    assert not E.get("mock")
    text = (ROOT / "README.md").read_text(encoding="utf8")
    for k, v in E["ext"].items():
        r = json.loads((ROOT / f"results/external_{k}_v2.json").read_text())
        assert r["res"] == v["res"] and r["n"] == v["n"]
        for mode in ("12", "II", "I"):
            assert f"{r['res'][mode]['red_flag']['auc']:.3f}" in text, (k, mode)
    assert E["part_b"]["ext"] == json.loads((ROOT / "results/part_b_external.json").read_text())


def test_nothing_leaves_the_folder():
    for f in ("docs/index.html", "README.md"):
        for link in re.findall(r'(?:src|href|srcset)="(?!https?:|#|data:|mailto:)([^"?#]+)', (ROOT / f).read_text(encoding="utf8")):
            assert ((ROOT / f).parent / link).exists(), (f, link)
