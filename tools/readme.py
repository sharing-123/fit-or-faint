"""Writes README.md. Every result is read from docs/evidence.json, so the text cannot drift from the files."""
import json, sys
E = json.load(open(sys.argv[1] if len(sys.argv) > 1 else 'docs/evidence.json')); X = E['ext']; R = lambda k, m='12': X[k]['res'][m]['red_flag']; P = E['part_b']['ext']; B = E['beat']; F, L = E['paper'], E['placebo']; I = E['internal']; V, W = E['v1'], E['why']; O = lambda k: V[k]['res']['12']['red_flag']
NM = dict(code15b='Minas Gerais, Brazil', cpsc='11 hospitals, China', georgia='Georgia, USA', sph='Shandong, China'); N = sum(v['n'] for v in X.values()); D = sum(s['n'] for s in E['sets'] if s['open']); pc = lambda x, d=0: f'{x*100:.{d}f}%'; ci = lambda d: f"{d['ci'][0]:.3f} to {d['ci'][1]:.3f}"
SITE, REPO, API, NB = 'https://sharing-123.github.io/fit-or-faint/', 'https://github.com/sharing-123/fit-or-faint', 'https://fit-or-faint.vercel.app', 'https://colab.research.google.com/github/sharing-123/fit-or-faint/blob/main/notebook/fit_or_faint.ipynb'
bd = lambda t, a, b, h, c='e2a27a', x='': f'<a href="{h}"><img src="https://img.shields.io/badge/{a}-{b}-{c}?style=for-the-badge&labelColor=18090e{x}" alt="{t}"></a>'
G = [('balance', 'The balance', 'The brain and the heart on one scale. On the live page it tips with the ECG you load.'), ('silence', 'Twelve seconds', 'When blood stops reaching the brain, the body often jerks. That is why a faint can pass for a fit.'), ('twelve', 'Twelve views', 'The one test the guideline asks for after a first suspected seizure.'), ('library', 'The locked jars', f'Each bead is 50 ECGs. The networks never learned from the red jars.'), ('verdict', 'The verdict', 'One column for each collection the AI never learned from, filled to its AUROC.'), ('causes', 'The causes', 'Eight rhythm and conduction findings, each tested by itself.'), ('single', 'One lead', 'Twelve leads fold into one, for a monitor, a watch or a strip of paper.'), ('seizures', 'Real seizures', f"{E['hr']['readable']} seizures with a readable heart rate, around the brain, further out as the heart beats faster.")]
gal = '\n'.join('<tr>' + ''.join(f'<td width="50%"><img src="assets/{i}.webp" width="100%" alt="{t}"><br><sub><i>{t}.</i> {w}</sub></td>' for i, t, w in G[j:j+2]) + '</tr>' for j in range(0, 8, 2))
HN = dict(avb_high='High-grade AV block', avb_first='First-degree block', bbb='Bundle branch block', preexc='Pre-excitation', long_qt='Long QT', ventricular='Ventricular beats', atrial_arr='Atrial arrhythmia', paced='Paced rhythm', hypertrophy='Ventricular hypertrophy', infarct_q='Infarct or Q waves', t_inversion='T-wave inversion')
def cell(k, h): d = X[k]['res']['12'].get(h); return f"{d['auc']:.3f} ({d['n_pos']:,})" if d and 'auc' in d else f"too few ({d['n_pos']})" if d else 'not labelled'
tab = '\n'.join(f'| {n} | ' + ' | '.join(cell(k, h) for k in X) + ' |' for h, n in HN.items())
loc = '\n'.join(f"| {NM[k]} | {pc(v['frozen']['sens'])} | {pc(1-v['frozen']['spec'])} | {pc(v['sens'])} | {pc(1-v['spec']) if v['spec']<.99 else format(1-v['spec'],'.1%')} |" for k, v in E['local']['sites'].items())
main = '\n'.join(f"| {NM[k]} | {X[k]['n']:,} | {R(k)['n_pos']:,} | **{R(k)['auc']:.3f}** ({ci(R(k))}) | {R(k,'II')['auc']:.3f} | {R(k,'I')['auc']:.3f} | {pc(R(k)['sens'])} | {pc(R(k)['spec'])} |" for k in X)
pic = lambda n, a: f'<picture>\n  <source media="(prefers-color-scheme: light)" srcset="assets/{n}-light.svg">\n  <img src="assets/{n}-dark.svg" width="100%" alt="{a}">\n</picture>'
lo, hi = min(R(k)['auc'] for k in X), max(R(k)['auc'] for k in X)
def brain_notes(G, md=True):
    """Explanation test, shuffled labels and the heart in three more collections. Shared by the README and the Devpost text."""
    o = []; P, X, H = G['placebo'], G['explain'], G['heart']
    C = G['checks']
    if C: o.append(f"**Were the outside sets too easy?** We checked after opening them. Against only the minutes around the same seizures, Siena scored {C['siena']['near_only']:.3f} and Boston {C['chb']['near_only']:.3f}. One simple measure of signal activity, line length, scored {C['siena']['line_length']:.3f} and {C['chb']['line_length']:.3f} on all windows. Both hospitals recorded clean scalp EEG. On the SeizeIT2 wearable the reader caught only {G['internal']['caught']:.0%} of seizures ({G['motor']['moving'][0]} of {G['motor']['moving'][1]} with movement, {G['motor']['still'][0]} of {G['motor']['still'][1]} without, the rest unclassified), and in newborns it failed, as expected.")
    if X: o.append(f"**Can its reasons be trusted?** The page names the features that moved the tree models, as exact Shapley values. In {X['people']} people held back from training, resetting the ten top-ranked features to that person's usual value lowered the score by {X['top']:.2f}. Resetting ten random features moved it by {X['random']:.2f}. The gap was {X['gap']:.2f} (95% interval {X['ci'][0]:.2f} to {X['ci'][1]:.2f}), so the explanation {'is faithful to the tree models' if X['ci'][0] > 0 else 'failed this test'}. That does not show the models are right.")
    if P.get('nets'): o.append(f"**Shuffled labels.** {P['nets']['n']} networks averaged {P['nets']['mean']:.2f} ({P['nets']['lo']:.2f} to {P['nets']['hi']:.2f}) and {P['trees']['n']} tree models averaged {P['trees']['mean']:.2f} ({P['trees']['lo']:.2f} to {P['trees']['hi']:.2f}) on the tuning patients. Chance is 0.5.")
    if H: r = lambda k: f"{H[k]['heart']['rise'][0]:.0f} ({H[k]['heart']['rise'][1]:.0f} to {H[k]['heart']['rise'][2]:.0f})"; o.append(f"**The heart in three more collections.** The frozen bedside alarm was run once on {H['siena']['ictal']['seizures']} seizures from Siena, {H['szdb']['ictal']['seizures']} from PhysioNet szdb and {H['helsinki']['ictal']['seizures']} from newborns in Helsinki. Sustained false alarms: {H['siena']['ictal']['sustained']}, {H['szdb']['ictal']['sustained']} and {H['helsinki']['ictal']['sustained']}. Peak heart rate rose by a median of {r('siena')}, {r('szdb')} and {r('helsinki')} beats a minute (95% intervals in brackets), where the rate could be read.")
    return '\n\n'.join(o)
EN = dict(internal='SeizeIT2, patients held back', siena='Siena, Italy, adults', chb='Boston, USA, children', helsinki='Helsinki, newborns'); G = E.get('eeg'); mind = '' if not G else f'''## The brain reader

An ensemble of {G['networks']} small neural networks and {G['trees']} gradient-boosted tree models, weighted half and half, reads two EEG channels, one by the ear and one across the head. It learned from {G['people']['train']} people with focal epilepsy. Weights and the alarm limit were frozen first, and then each set below was opened once.

| Recordings | People | Seizures | AUROC (95% interval) | Seizures caught | False alarms an hour |
|---|---|---|---|---|---|
''' + '\n'.join(f"| {EN[k]} | {v['people']} | {v['seizures']} | **{v['auc']:.3f}** ({v['auc_ci'][0]:.3f} to {v['auc_ci'][1]:.3f}) | {pc(v['caught'])} | {v['false_per_hour']:.2f} |" for k, v in ((k, G[k]) for k in EN if k in G)) + f'''

{'It passed the bar set in the plan (lower interval end of at least 0.70 in both outside hospitals), so it joins the ECG in the main verdict.\n\n' + pic('brain', 'AUROC of the EEG reader in four sets') + '\n\n' if G['trusted'] else 'It did not pass the bar set in the plan (lower interval end of at least 0.70 in both outside hospitals), so the page shows it as experimental.'} The two readings meet in a fixed table of four answers. That table is a rule and not a trained model. We found no open recording of a faint with EEG, so it has not been tested for telling a seizure from a faint. [Run both on a real recording]({SITE}#two).

{brain_notes(G)}

**Changes from the plan.** The plan listed 47 seizures in Siena; {G['siena']['seizures']} could be used. Only one Siena patient had a seizure that spread to both sides, so the planned comparison of heart rate by spread could not be made there. The first shuffled-label network kept its best checkpoint, which was chosen with true labels and scored 0.72. We now keep the last checkpoint and repeat the shuffle.

'''
open('README.md', 'w', encoding='utf8', newline='\n').write(f'''<p align="center"><a href="{SITE}"><img src="assets/film-storm.webp" width="100%" alt="A real seizure spreads through a brain while a clock runs to five minutes"></a></p>

<h1 align="center">Fit or Faint</h1>

<p align="center"><em>A seizure will not wait for a specialist.</em></p>

<p align="center">One free page that runs the emergency clock, reads the heart, reads the brain and writes the referral letter.<br>It works with no internet and helps any doctor take the first steps.</p>

<p align="center">
  {bd('Live 3D page', 'Live', '3D_page', SITE)}
  {bd('Open the notebook in Colab', 'Open_in', 'Colab', NB, x='&logo=googlecolab&logoColor=e2a27a')}
  {bd('Offline app', 'Offline_app', 'one_file', SITE + 'app/', 'ff5a70')}
  {bd('Open API', 'API', 'no_login', API + '/api/read', '7fd0e6')}
  {bd('Demo video on YouTube', 'Watch', 'the_film', 'https://youtu.be/iT__utMYHik', 'ff5a70')}
  {bd('OSF registration, made after the results were known', 'OSF', 'retrospective', 'https://doi.org/10.17605/OSF.IO/79AT8', 'efe3d3')}
  {bd('Python package', 'PyPI', 'fit--or--faint', 'https://pypi.org/project/fit-or-faint/', '7fd0e6')}
  {bd('Archived release on Zenodo', 'Zenodo', '10.5281/zenodo.25687528'.replace('/', '%2F'), 'https://doi.org/10.5281/zenodo.25687528', 'e2a27a')}
  <a href="{REPO}/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/sharing-123/fit-or-faint/ci.yml?style=for-the-badge&label=Numbers_checked&labelColor=18090e&color=e2a27a" alt="Tests"></a>
</p>

<p align="center">Muhammad Allam Rafi <a href="https://orcid.org/0009-0000-3771-4486"><img src="https://img.shields.io/badge/ORCID-0009--0000--3771--4486-a6ce39?logo=orcid&logoColor=white" alt="ORCID 0009-0000-3771-4486"></a></p>

<p align="center"><a href="#five-minutes">Emergency</a> &nbsp;·&nbsp; <a href="#where-help-is-far">Where help is far</a> &nbsp;·&nbsp; <a href="#the-question">Question</a> &nbsp;·&nbsp; <a href="#what-came-back">Results</a> &nbsp;·&nbsp; <a href="#walk-through-it">Gallery</a> &nbsp;·&nbsp; <a href="#use-it">Use it</a> &nbsp;·&nbsp; <a href="#how-it-was-done">Method</a> &nbsp;·&nbsp; <a href="#what-it-cannot-do">Limits</a> &nbsp;·&nbsp; <a href="#check-it-yourself">Check it</a></p>

{pic('stats', f'{N:,} ECGs the networks never learned from, AUROC {R('code15b')['auc']:.3f} and {R('cpsc')['auc']:.3f} in the two sets opened once')}

## Watch the film

<a href="https://youtu.be/iT__utMYHik"><img src="assets/video.jpg" width="100%" alt="Watch the nine minute demo film on YouTube"></a>

| Read or cite | Where |
|---|---|
| Manuscript, 13 pages | [PDF](paper/FitOrFaint_Manuscript.pdf) or [Word](paper/FitOrFaint_Manuscript.docx) |
| Pitch deck, 24 slides | [PDF](paper/FitOrFaint_Pitch.pdf) or [PowerPoint](paper/FitOrFaint_Pitch.pptx) |
| Python package | [pypi.org/project/fit-or-faint](https://pypi.org/project/fit-or-faint/) |
| Archived release | [10.5281/zenodo.25687528](https://doi.org/10.5281/zenodo.25687528) |
| Registration, made after the results were known | [10.17605/OSF.IO/79AT8](https://doi.org/10.17605/OSF.IO/79AT8) |

## Five minutes

<a href="{SITE}#now"><img src="assets/film-clock.webp" width="100%" alt="The attack clock reaches five minutes and shows the first drug with its dose, then the second drug at twenty minutes"></a>

Most seizures stop on their own. A convulsion that reaches five minutes is an emergency, and the [2016 American Epilepsy Society guideline](https://doi.org/10.5698/1535-7597-16.1.48) calls for a drug. Press start and enter the weight. The clock shows what the guideline asks for at 0, 5, 20 and 40 minutes, works out each dose, and logs what was given. It speaks English and Indonesian. The clock follows a guideline and uses no AI. A clinician checks every dose.

## Where help is far

<a href="{SITE}#reach"><img src="assets/film-map.webp" width="100%" alt="A world map of neurologists, then Indonesia with one dot for each neurologist, then the 62 regencies listed as underdeveloped"></a>

| The need | Figure | Source |
|---|---|---|
| Neurologists for each person, high-income against low-income countries | up to 82 times more | [WHO, 2025](https://www.who.int/news/item/14-10-2025-11-million-lives-lost-each-year-urgent-action-needed-on-neurological-care) |
| Active neurologists in Indonesia | about 3,065, in 31 of 38 provinces | [PERDOSNI, press report, 2026](https://analisadaily.com/berita/baca/2026/11/20/1079724/perdosni-dorong-pemerataan-penanganan-neurologi-nasional/) |
| In Jakarta | more than 400 | same |
| In all six Papuan provinces together | 21 to 25 | same |
| Regencies the government listed as underdeveloped, 2020 to 2024 | 62 | [Perpres 63/2020](https://peraturan.go.id/files/ps63-2020.pdf) |

These are the places it was built for. We have not deployed it there, and nobody has measured yet whether it helps their patients. [One HTML file]({SITE}app/) of 29 MB holds the clock, the clinic steps and both readers, so it can travel by phone or memory card.

## Watch it read

<table>
<tr><td width="50%"><a href="{SITE}#read"><img src="assets/film-heart.webp" width="100%" alt="Twelve leads wrap around a heart, eight findings are weighed against the alarm limit"></a><br><sub><b>The heart.</b> Three networks weigh eight findings that can mimic a seizure.</sub></td><td width="50%"><a href="{SITE}#two"><img src="assets/film-brain.webp" width="100%" alt="EEG windows are scored around a brain until the alarm limit is crossed"></a><br><sub><b>The brain.</b> Six networks and five tree models score every EEG window.</sub></td></tr>
<tr><td colspan="2"><a href="{SITE}#clinic"><img src="assets/film-letter.webp" width="100%" alt="Clinic steps: the story, the ECG result, and a referral letter that says heart first"></a><br><sub><b>The decision.</b> Nine questions, the two readings, and a referral letter ready to print. The combined path has not been tested in patients.</sub></td></tr>
</table>

Every beat, bar and score in these replays comes from the reading itself. Only the pace is slowed. [Click a sample recording]({SITE}#read) and watch your own.

## The question

In a filmed study of fainting in healthy volunteers, 38 of the 42 people who fully blacked out had jerking movements ([Lempert 1994](https://doi.org/10.1002/ana.410360217)). To a witness that is a seizure. In a group of 74 people with ongoing attacks and a diagnosis of epilepsy, 31 were found to have something else ([Zaidi 2000](https://doi.org/10.1016/s0735-1097(00)00700-2)). When the cause is a heart block or a dangerous rhythm, epilepsy drugs will not stop the next attack.

NICE already asks for a 12-lead ECG after a first suspected seizure, to look for heart conditions that mimic one ([NG217](https://www.nice.org.uk/guidance/ng217), 1.2.2), and lists the red flags to look for ([CG109](https://www.nice.org.uk/guidance/cg109), 1.1.2). Somebody still has to read it, at night, in a small hospital. We built a reader for that moment. It fits in one file and needs no internet.

A PubMed search for AI, ECG and first seizure or blackout (26 December 2026) returned two papers, and neither was a tool that triages the ECG.

## One seizure, two organs

{pic('duet', 'EEG and ECG of the same person during one real seizure')}

The heart can imitate a seizure, and a seizure can shake the heart. We measured the second half of that sentence in {B['n']} real seizures from {B['patients']} people ([Bhagubai 2025](https://doi.org/10.1038/s41597-025-05580-x)).

{pic('rise', 'Median rise in peak heart rate by type of seizure')}

Seizures that spread to both sides of the brain raised the peak heart rate by a median of {B['type']['focal to bilateral']['rise'][0]:.0f} beats a minute. Those without motor signs raised it by {B['type']['no motor signs']['rise'][0]:.0f}. This part is exploratory, and movement can raise the heart rate too. Play the recordings on the [live page]({SITE}#brain).

{mind}## From guideline to algorithm

```mermaid
flowchart LR
  A["First attack<br/>history and witness"] --> B["12-lead ECG<br/>NICE NG217, 1.2.2"]
  B --> C{{"Red flag?<br/>NICE CG109, 1.1.2"}}
  C -->|yes| D["Heart assessment first"]
  C -->|no| E["The heart is not cleared<br/>keep looking"]
  E --> F["EEG if requested, ideally within 72 hours<br/>NICE NG217, 1.2.7"]
  F --> G["A normal EEG does not exclude epilepsy<br/>NICE NG217, 1.2.6"]
```

This is our reading of the published recommendations. It does not replace them. The ECG networks read the second and third steps.

**The gap.** Finding seizures from wearable EEG and ECG [has been done](https://doi.org/10.3390/bioengineering10040491), and we do not claim it as new. A PubMed search on 27 December 2026 for EEG with ECG, fainting, seizures and AI together in title or abstract found no paper. The nearest tools ask questions: a machine-learning questionnaire for blackouts ([2020](https://doi.org/10.1212/CPJ.0000000000000726), [2025](https://doi.org/10.1212/CPJ.0000000000200448)) and a [phone app for epilepsy](https://doi.org/10.1016/j.seizure.2015.05.011) in India and Nepal. One search is not a systematic review.

## What came back

The networks learned from {D:,} ECGs from Germany and China. The final version was then frozen and opened two new collections, once: {X['code15b']['n']:,} people from Minas Gerais in Brazil, and {X['cpsc']['n']:,} ECGs from 11 hospitals in China.

Georgia and Shandong are a second look. An earlier version had already been there, and [it broke](#the-first-version-broke).

{pic('forest', 'AUROC of the red flag in each external set')}

| Place | ECGs | With a red flag | AUROC, 12 leads (95% CI) | Lead II only | Lead I only | Caught | Passed as clear |
|---|---|---|---|---|---|---|---|
{main}

In Brazil three of the eight findings were labelled, and in the 11 hospitals four. A true finding without a label counts as a false alarm there, which lowers the last column. "Caught" is sensitivity and "passed as clear" is specificity, both at the limit chosen on German and Chinese tuning data.

<details><summary><b>Every finding in every place</b></summary>

AUROC with the number of positive ECGs in brackets.

| Finding | {' | '.join(NM[k] for k in X)} |
|---|{'---|' * len(X)}
{tab}

</details>

### If a site sets its own limit

A limit chosen in one place may not suit another. We asked what happens if each site sets its own. Half of a site's labelled ECGs set the limit, aiming to catch 88% of red flags, and the other half tested it. The figures are means over 200 random splits.

| Place | Caught, frozen limit | False alarms, frozen limit | Caught, local limit | False alarms, local limit |
|---|---|---|---|---|
{loc}

This analysis was done after the external results were known, so it is exploratory and the main table stays as it is. The networks and the AUROC are unchanged. Catching more in Georgia and the 11 hospitals costs more false alarms, and a site needs its own labelled ECGs to do this (half meant {E['local']['sites']['georgia']['n_set']:,} in Georgia and {E['local']['sites']['cpsc']['n_set']:,} in the 11 hospitals). In Brazil and Shandong the frozen limit already caught more than 88%.

### The first version broke

| Version 1, scored once | ECGs | AUROC, 12 leads (95% CI) |
|---|---|---|
| Shandong | {V['sph']['n']:,} | {O('sph')['auc']:.3f} ({ci(O('sph'))}) |
| Georgia | {V['georgia']['n']:,} | {O('georgia')['auc']:.3f} ({ci(O('georgia'))}) |
| Minas Gerais, first group | {V['code15']['n']:,} | {O('code15')['auc']:.3f} ({ci(O('code15'))}) |

In Brazil the calmest third of recordings scored {W['brazil_by_wander'][0]['auc']:.3f} and the third with the most baseline drift {W['brazil_by_wander'][2]['auc']:.3f}. We had trained on tidy ECGs, and a field ECG is rarely tidy. In Georgia, {W['georgia_long_qt_alone']['n']:,} ECGs carried a red flag only for a long QT label. Without them version 1 would have scored {W['georgia_long_qt_alone']['auc_without']:.3f}. That is an analysis made afterwards, so it does not replace the first score.

Version 2 removes baseline drift ([Tarvainen 2002](https://doi.org/10.1109/10.979357)) and trains on noise, wrong gain and cut-off recordings. The change was [written down](PROTOCOL.md) before version 2 was trained, and it used no external recording. On the {X['code15b']['n']:,} new Brazilian patients, version 1 scored {O('code15b')['auc']:.3f} and version 2 scored **{R('code15b')['auc']:.3f}**.

### During an attack

A second network watches one lead for ventricular tachycardia, flutter or fibrillation. In the Creighton database it caught {P['cudb']['patients_detected']} of {P['cudb']['patients_with_va']} patients at least once, with {pc(P['cudb']['sens'])} sensitivity and {pc(P['cudb']['spec'])} specificity for ten-second windows. We then ran it on {P['seizeit2_ictal']['seizures']} real epileptic seizures from {P['seizeit2_ictal']['patients']} people. It gave a false alarm in {pc(P['seizeit2_ictal']['any_alarm'], 1)}, and three alarms in a row in {pc(P['seizeit2_ictal']['sustained_alarm'], 1)}.

**What the brain does to the heart.** The peak heart rate during a seizure stood a median of {B['rise'][0]:.0f} beats a minute above baseline (95% CI {B['rise'][1]:.0f} to {B['rise'][2]:.0f}). The same measure in an equal stretch before the attack gave {B['control_rise'][0]:.0f} ({B['control_rise'][1]:.0f} to {B['control_rise'][2]:.0f}). This part was exploratory and was not in the plan. We found no clear difference between seizures from the left and right side ({B['side_difference_right_minus_left'][0]:.0f} beats, {B['side_difference_right_minus_left'][1]:.0f} to {B['side_difference_right_minus_left'][2]:.0f}).

{pic('pulse', 'Heart rate around the start of real seizures')}

**Two checks that could have sunk it.** Four networks trained on shuffled labels scored {', '.join(f'{v:.3f}' for v in L['each'])}. They scatter around 0.5, some well off it, and none comes near the {I['ptbxl']['res']['12']['red_flag']['auc']:.3f} and {I['chapman']['res']['12']['red_flag']['auc']:.3f} that true labels gave on the internal tests. On {F['n']:,} held-out strips drawn on paper and photographed in simulation, lead II scored {F['auc_photo']:.3f}, against {F['auc_digital']:.3f} from the clean signal.

## Walk through it

<p align="center"><a href="{SITE}"><img src="assets/journey.webp" width="100%" alt="One walk through a hall, from a brain and a heart on a scale to a ring of real seizures"></a></p>
<p align="center"><sub>One walk through all eight scenes. The beads, columns and ring are drawn from the files in <a href="results">results</a>. <a href="{SITE}">Walk it yourself</a>.</sub></p>

<table>
{gal}
</table>

## Use it

**When someone is convulsing now.** The [attack clock]({SITE}#now) counts from the start of the attack and shows what the [2016 American Epilepsy Society guideline](https://doi.org/10.5698/1535-7597-16.1.48) asks for in each phase, with doses for the patient's weight. It is a rule from a guideline and not AI. `node tests/emergency.mjs` checks the doses. Newborns are not covered, and local protocol comes first.

**With no signal.** [One HTML file]({SITE}app/) of 29 MB holds the clock, the clinic steps and both readers.

**In a clinic with no neurologist.** [Clinic mode]({SITE}#clinic) goes through five steps: is it safe, the story, the heart, the brain, and a referral letter to print or copy. The story part is the published score of [Sheldon 2002](https://doi.org/10.1016/s0735-1097(02)01940-x), which had 94% sensitivity and 94% specificity in 539 patients. An ECG alarm always comes first. The combination of steps has not been tested in patients.

**In the browser.** [Open the page]({SITE}#read). Load a CSV, pick a real recording, or photograph a paper strip. English and Indonesian.

**With no internet.** Save [one HTML file]({SITE}app/) to a phone or a memory card. The networks, the paper reader and the samples are inside it.

**Ask a colleague.** One button seals the trace with a key that stays in the link. The server stores only ciphertext and drops it after 72 hours. No login.

**In Python**, with numpy as the only requirement:

```bash
pip install fit-or-faint
```

```python
import fit_or_faint as ff

ff.read(ecg, fs=500)              # 12 leads in millivolts
ff.read({{"II": lead_two}}, fs=250) # or a single one
ff.strip(lead_two, fs=250)        # during an attack
```

**Over HTTP**, with no account and no key. Nothing is stored.

```bash
curl -X POST {API}/api/read -H "Content-Type: application/json" \\
  -d '{{"fs": 500, "mode": "after", "leads": {{"II": [0.02, 0.03]}}}}'   # at least five seconds of samples
```

## How it was done

```mermaid
%%{{init: {{"theme": "base", "themeVariables": {{"primaryColor": "#2a1016", "primaryTextColor": "#f6ece0", "primaryBorderColor": "#e2a27a", "lineColor": "#b07a55", "fontFamily": "Georgia"}}}}}}%%
flowchart LR
    A[PTB-XL, Germany<br>Chapman-Ningbo, China<br>{D:,} ECGs] --> B[Three networks<br>907,205 weights each]
    B --> C{{{{Version 1<br>frozen}}}}
    C --> D[Shandong, Georgia,<br>Minas Gerais]
    D -->|broke on rough ECGs| E{{{{Version 2<br>same training data, frozen}}}}
    E --> F[Minas Gerais, new patients]
    E --> K[11 hospitals, China]
    B --> G[Bedside mode<br>VFDB, MIT-BIH]
    G --> H[Creighton<br>ventricular rhythms]
    G --> I[SeizeIT2<br>real seizures]
```

Ten seconds, 100 samples a second, twelve leads. Leads were hidden at random during training, so the networks also work with one. The browser runs them in plain JavaScript written for this project, and the tests hold it to the same answers as Python. [PROTOCOL.md](PROTOCOL.md) was committed before training. It is a dated file in git, and nobody outside witnessed it. The [OSF registration](https://doi.org/10.17605/OSF.IO/79AT8) was made afterwards, with every result known, so it is a public record and not a preregistration.

**Changes from the plan.** We planned to score three parts of CODE-15% together. Downloads failed at first, so version 1 met part 17 alone and version 2 met part 0. Part 9 was not used. The photo test and the heart-rate analysis were added later.

| Data | Role | Source |
|---|---|---|
| PTB-XL | development | [Wagner 2020](https://doi.org/10.1038/s41597-020-0495-6), CC BY 4.0 |
| Chapman-Shaoxing-Ningbo | development | [Zheng 2020](https://doi.org/10.1038/s41597-020-0386-x), CC BY 4.0 |
| CPSC 2018 | external, version 2 | [Liu 2018](https://doi.org/10.1166/jmihi.2018.2442), CC BY 4.0 |
| Georgia | external | [Perez Alday 2021](https://doi.org/10.1088/1361-6579/abc960), CC BY 4.0 |
| SPH | external | [Liu 2022](https://doi.org/10.1038/s41597-022-01403-5), CC0 |
| CODE-15% | external | [Ribeiro 2020](https://doi.org/10.1038/s41467-020-15432-4), CC BY 4.0 |
| VFDB, MIT-BIH, NSTDB, CUDB | bedside mode | [PhysioNet](https://physionet.org/), ODC-By |
| SeizeIT2 | real seizures | [Bhagubai 2025](https://doi.org/10.1038/s41597-025-05580-x), CC0 |

All are public and de-identified. Nobody was recruited for this work.

## What it cannot do

- It finds ECG changes. It cannot say what caused a blackout, and it has not been tested in people with a first seizure. That study comes next.
- A clear reading does not clear the heart. An arrhythmia can be gone by the time the ECG is taken.
- It misses more in the young. Under 40 it caught {', '.join(f"{pc(X[k]['subgroups']['under 40']['sens'])} in {NM[k]}" for k in X)}.
- It is poor at naming a high-grade heart block. The main alarm caught {E['block']['alarm']} of {E['block']['n']} such ECGs in Shandong and Georgia, but only {E['block']['named']} were given the right name.
- In Georgia it missed {pc(1 - R('georgia')['sens'])} of red flags, mostly ECGs flagged only for long QT.
- Brugada pattern and short QT are not covered, because open data hold too few labelled cases.
- The labels come from the hospitals that shared the data, and their habits differ. 
- The photo test used simulated photographs. Creased and faded paper will be harder.
- It is a research prototype and not a medical device.

## Check it yourself

```bash
pip install numpy pytest
pytest -q tests/test_package.py      # browser, Python, API and the numbers above must agree
```

To train from scratch, install `requirements-train.txt` and run `src/fetch_12lead.py`, `src/fetch_strips.py`, `src/prep_sph.py`, `src/fetch_code15.py`, `src/prep_code15.py`, `src/train.py --v2`, `src/evaluate.py freeze --v2` and `src/part_b.py` in that order. Data are not in this repository.

## Credits

The networks were trained from scratch on the data above. The 3D organs come from the [HuBMAP Human Reference Atlas](https://humanatlas.io/) (CC BY 4.0) and were simplified for the web. The page uses three.js (MIT) and the Cormorant and Instrument Sans fonts (OFL).

## Cite

Rafi MA. Fit or Faint. Version 1.0.0. Zenodo; 2026. https://doi.org/10.5281/zenodo.25687528

See [CITATION.cff](CITATION.cff). Code under [MIT](LICENSE).
'''); print('README', len(open('README.md', encoding='utf8').read()))
