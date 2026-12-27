"""Writes notebook/fit_or_faint.ipynb and runs it, so the saved outputs always come from the code above them."""
import sys; from pathlib import Path; import nbformat as nf; from nbclient import NotebookClient
ROOT = Path(__file__).resolve().parent.parent; REPO, SITE = 'https://github.com/sharing-123/fit-or-faint', 'https://sharing-123.github.io/fit-or-faint/'; RAW = 'https://raw.githubusercontent.com/sharing-123/fit-or-faint/main/assets/'; cells = []
md = lambda s: cells.append(nf.v4.new_markdown_cell(s.strip())); code = lambda s: cells.append(nf.v4.new_code_cell(s.strip())); clip = lambda n, a: f'<p align="center"><img src="{RAW}{n}.webp" width="100%" alt="{a}"></p>'
md(f"""{clip('banner', 'Fit or faint, a brain and a heart on a balance')}
<p align="center"><a href="{SITE}">Live 3D page</a> &nbsp;·&nbsp; <a href="{REPO}">Repository</a> &nbsp;·&nbsp; <a href="https://fit-or-faint.vercel.app/api/read">API</a></p>

# Fit or Faint

Someone collapses and jerks. It looks like epilepsy, and sometimes the heart did it. This notebook runs the networks on real ECGs, shows where they looked, and redraws every result from the files in the repository.

In Colab choose Runtime and then Run all. No GPU, no sign-in to any dataset, about two minutes. This is a research prototype and not a medical device.""")
md('## The live page\n\nScroll inside the frame.'); code(f'from IPython.display import IFrame\n\nIFrame("{SITE}", width="100%", height=700)')
md('## 1. Fetch the networks'); code(f"""import os

if not os.path.exists("fit_or_faint.py"):
    if not os.path.exists("fit-or-faint"):
        !git clone -q --depth 1 {REPO}
    %cd -q fit-or-faint

import json
import matplotlib.pyplot as plt
import numpy as np
import fit_or_faint as ff

E = json.load(open("docs/evidence.json"))
real = ff.samples()
for name, leads, source in real["after"]:
    print(f"{{name:40s}} {{source}}")""")
md('These recordings come from a hospital that played no part in training. They were drawn at random with a fixed seed, so some may be read wrongly.')
md('## 2. Read them all'); code("""for name, leads, _ in real["after"]:
    r = ff.read(leads, fs=100)
    found = [f"{k} {v['risk']:.0%}" for k, v in list(r.items())[:8] if v["flag"]]
    print(f"{name:40s} red flag: {'YES' if r['Any rhythm red flag']['flag'] else 'no ':4s} {', '.join(found)}")""")
md('## 3. See the trace'); code("""INK, PAPER, GRID = "#1b0d12", "#fff4ee", "#eda797"
def draw(name, leads, title=""):
    fig, axes = plt.subplots(6, 2, figsize=(14, 8), sharex=True, facecolor=PAPER)
    for ax, (k, v) in zip(axes.T.flat, leads.items()):
        t = np.arange(len(v)) / 100
        ax.set_facecolor(PAPER); ax.plot(t, v - np.median(v), color=INK, lw=1); ax.set_xticks(np.arange(0, 10.1, .2), minor=True); ax.grid(True, which="both", color=GRID, lw=.35)
        ax.set_ylabel(k, rotation=0, color="#8d1230", weight="bold"); ax.set_yticklabels([]); ax.tick_params(length=0, which="both", colors=INK); [s.set_visible(False) for s in ax.spines.values()]
    fig.suptitle(title or name, color=INK, fontsize=16); plt.tight_layout(); plt.show()

draw(*real["after"][0][:2])""")
md('## 4. One lead is enough to run\n\nBlank everything except lead II, as on a bedside monitor, then lead I, as on a watch.'); code("""for name, leads, _ in real["after"]:
    out = [ff.read({k: leads[k]}, fs=100)["Any rhythm red flag"] for k in ("II", "I")]
    print(f"{name:40s} lead II {out[0]['risk']:5.0%} {'flag' if out[0]['flag'] else '    '}   lead I {out[1]['risk']:5.0%} {'flag' if out[1]['flag'] else ''}")""")
md('## 5. During an attack\n\nTen seconds of one lead. Is it a ventricular rhythm, or a brain seizure shaking the electrodes?'); code("""fig, axes = plt.subplots(len(real["during"]), 1, figsize=(14, 7), facecolor=PAPER, sharex=True)
for ax, (name, leads, source) in zip(axes, real["during"]):
    v = leads["II"]; hit = ff.strip(v, fs=100)
    ax.set_facecolor(PAPER); ax.plot(np.arange(len(v)) / 100, v, color="#c4122f" if hit else INK, lw=1.1); ax.set_yticks([]); ax.tick_params(colors=INK); [s.set_visible(False) for s in ax.spines.values()]
    ax.set_title(f"{name}  |  {'VENTRICULAR RHYTHM' if hit else 'no ventricular rhythm'}", loc="left", color=INK, fontsize=11)
plt.tight_layout(); plt.show()""")
md("""## 6. One seizure, two organs

EEG and ECG from the same person at the same moment (SeizeIT2, CC0). For each type we took the seizure closest to that type's median rise among those with both signals readable. The shaded band is the seizure as marked in the EEG.""")
code("""import base64
DUET = json.load(open("docs/duet.json")); NIGHT, ICE, ICE2, GARNET, COPPER, SOFT = "#0c0508", "#9fe0f2", "#5fa9bd", "#ff5a70", "#e2a27a", "#d9c6bd"
i16 = lambda s: np.frombuffer(base64.b64decode(s), "<i2").astype(float)
def duet(q, a=-5, b=25):
    eeg, ecg = i16(q["eeg"]).reshape(2, -1), i16(q["ecg"]); t = np.arange(len(ecg)) / 100 - DUET["before"]; w = (t >= a) & (t <= b)
    fig = plt.figure(figsize=(15, 8.2), facecolor=NIGHT); gs = fig.add_gridspec(4, 1, height_ratios=[1, 1, 1.1, 1.1], hspace=.12)
    for k, (v, c, name) in enumerate([(eeg[0], ICE, "Brain\\nEEG, ear"), (eeg[1], ICE2, "Brain\\nEEG, across"), (ecg, GARNET, "Heart\\nECG")]):
        ax = fig.add_subplot(gs[k]); ax.set_facecolor(NIGHT); s = np.quantile(np.abs(v), .99) * 1.6
        for lw, al in ((5, .07), (2.6, .16), (1, 1)): ax.plot(t[w], np.clip(v[w] / s, -1, 1), color=c, lw=lw, alpha=al)
        ax.axvspan(max(0, a), min(q["dur"], b), color=ICE, alpha=.06, lw=0); ax.set(xlim=(a, b), ylim=(-1.05, 1.05), yticks=[], xticks=[]); ax.set_ylabel(name, rotation=0, ha="right", va="center", color=c, fontsize=12, labelpad=12); [x.set_visible(False) for x in ax.spines.values()]
    ax = fig.add_subplot(gs[3]); ax.set_facecolor(NIGHT); ax.fill_between(q["t"], q["hr"], min(q["hr"]) - 5, color=GARNET, alpha=.18, lw=0); ax.plot(q["t"], q["hr"], color=GARNET, lw=2.4); ax.axvspan(0, q["dur"], color=ICE, alpha=.06, lw=0); ax.axvspan(a, b, fill=False, ec=COPPER, lw=1.2)
    ax.set(xlim=(q["t"][0], q["t"][-1]), xlabel="Seconds from the start of the seizure"); ax.set_ylabel("Beats\\na minute", rotation=0, ha="right", va="center", color=GARNET, fontsize=12, labelpad=12); ax.tick_params(colors=SOFT, length=0); ax.xaxis.label.set_color(SOFT); [x.set_visible(False) for x in ax.spines.values()]
    fig.suptitle(f"{q['title']}: the heart rose by {q['rise']} beats a minute (typical: {q['typical']})", color="#f6ece0", fontsize=20, family="serif", y=.95); plt.show()

for q in DUET["items"]:
    duet(q)""")
md("## 7. The further it spreads, the harder the heart runs\n\nMedian rise in peak heart rate with 95% intervals, resampled by patient. This is exploratory, and movement can raise the heart rate too.")
code("""T = E["beat"]["type"]; rows = [("Spreads to both sides", T["focal to bilateral"], GARNET), ("Large movements", T["hyperkinetic"], COPPER), ("Automatisms", T["automatisms"], COPPER), ("No motor signs", T["no motor signs"], ICE), ("Before the attack", dict(rise=E["beat"]["control_rise"], n=E["beat"]["n"], patients=E["beat"]["patients"]), "#a98f89")][::-1]
fig, ax = plt.subplots(figsize=(13, 4.6), facecolor=NIGHT); ax.set_facecolor(NIGHT)
for y, (n, v, c) in enumerate(rows):
    m, lo, hi = v["rise"]; ax.plot([lo, hi], [y, y], color=c, lw=5, alpha=.45, solid_capstyle="round"); ax.scatter(m, y, s=230, color=c, zorder=3); ax.text(hi + 1.5, y, f"+{m:.0f}", color=c, va="center", fontsize=17, family="serif"); ax.text(-1.5, y, f"{n}\\n{v['n']} seizures, {v['patients']} people", color="#f6ece0", ha="right", va="center", fontsize=11)
ax.set(xlim=(0, 85), yticks=[], xlabel="Beats a minute above baseline"); ax.tick_params(colors=SOFT, length=0); ax.xaxis.label.set_color(SOFT); [x.set_visible(False) for x in ax.spines.values()]; plt.subplots_adjust(left=.24); plt.show()""")
md(f"{clip('verdict', 'Glass columns filled to the AUROC in each place')}\n\n## 8. The external tests\n\nWeights and limits were frozen first. Minas Gerais and the 11 hospitals were opened once, after that. Georgia and Shandong are a second look, because an earlier version had already been there.")
code("""BG, PEARL = "#0c0508", "#f6ece0"; HUE = dict(code15b="#7fd0e6", cpsc="#e2a27a", georgia="#ff5a70", sph="#f0e4d6"); NAME = dict(code15b="Minas Gerais, Brazil", cpsc="11 hospitals, China", georgia="Georgia, USA", sph="Shandong, China")
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG, "text.color": PEARL, "axes.labelcolor": PEARL, "xtick.color": PEARL, "ytick.color": PEARL, "axes.edgecolor": "#57343a", "font.size": 12})
rows = [(k, m, v["res"][m]["red_flag"]) for k, v in E["ext"].items() for m in ("12", "II", "I")][::-1]
fig, ax = plt.subplots(figsize=(12, 5))
for y, (k, m, d) in enumerate(rows):
    ax.plot(d["ci"], [y, y], color=HUE[k], lw=4 if m == "12" else 2); ax.scatter(d["auc"], y, color=HUE[k], s=150 if m == "12" else 50, zorder=3); ax.text(1.005, y, f"{d['auc']:.3f}", va="center")
ax.set_yticks(range(len(rows)), [f"{NAME[k]}, {'12 leads' if m == '12' else 'lead ' + m}" for k, m, _ in rows]); ax.set_xlim(.7, 1); ax.set_xlabel("AUROC for any rhythm or conduction red flag"); ax.spines[["top", "right"]].set_visible(False); plt.tight_layout(); plt.show()""")
code("""print(f"{'finding':26s}" + "".join(f"{NAME[k]:>24s}" for k in E["ext"]))
for h in E["ext"]["georgia"]["res"]["12"]:
    cells = [E["ext"][k]["res"]["12"].get(h) for k in E["ext"]]
    print(f"{h:26s}" + "".join(f"{(format(d['auc'], '.3f') + ' (' + str(d['n_pos']) + ')') if d and 'auc' in d else 'too few' if d else 'not labelled':>24s}" for d in cells))""")
md('### The first version broke\n\nIt had learned from tidy ECGs and failed on recordings with a drifting baseline. Version 2 fixes that, and both versions were then scored on the same new patients in Brazil.')
code("""for k, name in dict(sph="Shandong", georgia="Georgia", code15="Minas Gerais, first group", code15b="Minas Gerais, new patients").items():
    d = E["v1"][k]["res"]["12"]["red_flag"]; print(f"version 1  {name:28s} {d['auc']:.3f}")
print(f"version 2  {'Minas Gerais, new patients':28s} {E['ext']['code15b']['res']['12']['red_flag']['auc']:.3f}")
print("version 1 in Minas Gerais, by baseline drift:", [w["auc"] for w in E["why"]["brazil_by_wander"]])""")
md("""### The brain reader, tested away from home

Six small networks and five tree models read two EEG channels. They learned from SeizeIT2, then the weights and the alarm limit were frozen and each set was opened once. Newborns are a group it was not built for.""")
code("""G = E["eeg"]; S = [("internal", "SeizeIT2, held back", ICE2), ("siena", "Siena, adults", ICE), ("chb", "Boston, children", COPPER), ("helsinki", "Helsinki, newborns", "#a98f89")][::-1]
fig, ax = plt.subplots(figsize=(13, 4.4)); ax.axvline(.5, color="#57343a", ls="--"); ax.axvline(.7, color=COPPER, ls=":", alpha=.7)
for y, (k, n, c) in enumerate(S):
    v = G[k]; ax.plot(v["auc_ci"], [y, y], color=c, lw=5, alpha=.5, solid_capstyle="round"); ax.scatter(v["auc"], y, s=200, color=c, zorder=3); ax.text(1.01, y, f"{v['auc']:.3f}   caught {v['caught']:.0%} at {v['false_per_hour']:.1f} false alarms an hour", va="center", color=c, fontsize=12)
ax.set_yticks(range(4), [f"{n}\\n{G[k]['people']} people, {G[k]['seizures']} seizures" for k, n, _ in S]); ax.set_xlim(.45, 1); ax.set_xlabel("AUROC, seizure against seizure-free windows. Dashed: chance. Dotted: the bar set in the plan"); ax.spines[["top", "right"]].set_visible(False); plt.tight_layout(); plt.show()""")
md('## 9. What a seizure does to the heart\n\nHeart rate around the start of real epileptic seizures, each compared with its own baseline.'); code("""B = E["beat"]; q = B["curve"]; t = np.array(q["t"]); fig, ax = plt.subplots(figsize=(12, 4.5))
ax.fill_between(t, q["q1"], q["q3"], color="#ff5a70", alpha=.18, lw=0); ax.plot(t, q["med"], color="#ff5a70", lw=3); ax.axvline(0, color="#e2a27a", ls="--"); ax.set_ylim(-15, 60); ax.set_xlabel("seconds from seizure onset"); ax.set_ylabel("beats a minute above baseline"); ax.spines[["top", "right"]].set_visible(False)
ax.set_title(f"{B['n']} seizures, {B['patients']} people. Peak rise {B['rise'][0]:.0f} ({B['rise'][1]:.0f} to {B['rise'][2]:.0f}), same measure before the attack {B['control_rise'][0]:.0f}", loc="left", fontsize=12); plt.tight_layout(); plt.show()""")
md('## 10. Your own ECG\n\nPut a CSV with one column per lead, in millivolts, next to this notebook. Change the name and the sampling rate, then remove the `#`.'); code("""import csv

def from_csv(path):
    rows = list(csv.DictReader(open(path)))
    return {k: np.array([float(r[k]) for r in rows], np.float32) for k in rows[0] if k in ff.LEADS}

# ff.read(from_csv("my_ecg.csv"), fs=500)""")
md(f"""## 11. Keep in mind

The networks find ECG changes. They cannot say what caused a blackout, and they have not been tested in people with a first seizure. A clear reading does not clear the heart. Brugada pattern and short QT are not covered. The [repository]({REPO}#what-it-cannot-do) has the full list, the analysis plan and the training code.""")
for i, c in enumerate(cells): c['id'] = f'cell-{i:02d}'
nb = nf.v4.new_notebook(cells=cells, metadata={'colab': {'provenance': [], 'toc_visible': True}, 'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}, 'language_info': {'name': 'python'}}); NotebookClient(nb, timeout=300, record_timing=False, resources={'metadata': {'path': str(ROOT)}}).execute(); nb.metadata['language_info'] = {'name': 'python'}; nf.validate(nb); out = nf.writes(nb) + '\n'
if 'project\\\\fit' in out.lower() or 'users/allam' in out.lower().replace('\\\\', '/'): sys.exit('an output contains a local path')
(ROOT / 'notebook/fit_or_faint.ipynb').write_text(out, encoding='utf-8', newline='\n')
for c in cells:
    for o in c.get('outputs', []): print('>>', ''.join(o.get('text', '') or o.get('data', {}).get('text/plain', '')).strip()[:1200])
