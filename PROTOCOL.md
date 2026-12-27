# Analysis protocol

Written on 26 December 2026, before any model was trained and before any label in the external sets was compared with a prediction.
This file is timestamped only by git. It is not a registration.

## Question

A person collapses and shakes. Was it the brain or the heart?
NICE NG217 (1.2.2) asks for a 12-lead ECG after every first suspected seizure, to find cardiac conditions that mimic one.
NICE CG109 (1.1.2.2 and 1.1.2.3) lists the ECG findings that count as red flags after a transient loss of consciousness.
Can one small network, running offline, read those findings from 12 leads or from a single lead, in hospitals and countries it has never seen?
And does it stay quiet during real epileptic seizures?

## What the model does not claim

No open dataset links an ECG to the adjudicated cause of a blackout. The target is the ECG finding, not the diagnosis of the patient.
A normal ECG does not exclude a cardiac cause. Brugada pattern and short QT have too few open labels and are not covered.

## Part A. The ECG after the attack

| Role | Data | Country |
|---|---|---|
| Development | PTB-XL folds 1-8, Chapman-Ningbo 80% | Germany, China |
| Tuning, thresholds, calibration | PTB-XL fold 9, Chapman-Ningbo 10% | same |
| Internal test | PTB-XL fold 10, Chapman-Ningbo 10% | same |
| External test 1 | Georgia 12-lead database | USA |
| External test 2 | SPH, Shandong Provincial Hospital | China, other hospital |
| External test 3 | CODE-15%, parts 0, 9 and 17, one exam per patient | Brazil |

Heads: high-grade AV block (2nd or 3rd degree), first-degree AV block, complete bundle branch block, pre-excitation,
long QT, ventricular arrhythmia (including ectopic beats), sustained atrial arrhythmia, paced rhythm,
ventricular hypertrophy, infarction or pathological Q waves, T-wave inversion.

**Primary endpoint:** AUROC of the rhythm-and-conduction red flag (any of the first eight heads) with 12 leads, in Georgia and in SPH, each reported separately.
CODE-15% has labels for only three of these heads (first-degree block, bundle branch block, atrial fibrillation), so it is a secondary external test.
**Secondary:** every head by itself; lead I only and lead II only; sensitivity and specificity at a threshold fixed on the tuning set; calibration; age and sex subgroups.

## Part B. The strip during the attack

Development: MIT-BIH Malignant Ventricular Ectopy (VFDB) and MIT-BIH Arrhythmia, split by patient.
External sensitivity: Creighton University (CUDB). External specificity: SeizeIT2, wearable ECG around every annotated epileptic seizure.
Ventricular flutter, fibrillation and tachycardia against everything else, in 10-second windows.
The classifier learns only from contrasts inside the cardiac databases, so it cannot use "which database" as a shortcut to "seizure".
**Endpoint:** share of real seizures with a false ventricular alarm, and sensitivity for ventricular arrhythmia in CUDB, at a threshold fixed in development.

## Rules

1. External sets are scored once, with frozen weights and frozen thresholds. Any later run is reported as a later run.
2. 95% confidence intervals come from 1,000 bootstrap resamples, by patient where patients repeat.
3. Placebo check: the same pipeline is trained on shuffled labels and must fall to an AUROC of about 0.5.
4. Every result is reported, including the ones that disappoint.

# Amendment 1

Written on 27 December 2026, after version 1 was scored on the three external sets and before version 2 was trained or any new set was opened.

## What version 1 showed

AUROC for the red flag with 12 leads: Shandong 0.993, Georgia 0.895, Minas Gerais 0.845. These first scores stay in the report as they are.
Looking for the cause in Minas Gerais, using scores already computed: recordings with a calm baseline scored 0.971, those with the most baseline wander 0.639.
Version 1 was trained on tidy recordings and breaks on raw ones. A field ECG is often raw, so this has to be fixed.
In Georgia most misses had long QT as their only red flag. Nothing is changed for that.

## Version 2

Same training, tuning and internal test recordings as version 1, same network, same number of networks. No external recording is used for training or tuning. Three changes:

1. Every input passes through a baseline remover (smoothness-prior detrending, half-power point 0.5 Hz) before the network, in training and in use.
2. Training adds rough conditions: offsets, large baseline wander, recorded muscle and electrode noise (MIT-BIH Noise Stress Test), wrong gain, and recordings cut to 5 to 9 seconds.
3. The red-flag limit is set for 95% sensitivity on the tuning data instead of 90%, because a triage tool should miss less.

## New external sets, opened once

| Role | Data | Country |
|---|---|---|
| Confirmation 1 | CODE-15% part 0, one exam per patient, patients in part 17 removed | Brazil |
| Confirmation 2 | CPSC 2018 training set (PhysioNet Challenge 2021 copy) | China, 11 hospitals |

**Primary endpoint for version 2:** AUROC of the rhythm red flag with 12 leads in each of the two confirmation sets, reported separately.
In both sets only some of the eight findings are labelled, so true but unlabelled findings count as false alarms. Results for each labelled finding are reported next to the composite.
Version 2 is also run on Georgia, Shandong and part 17. Those are second looks and are labelled as such.
If version 2 is not better in Confirmation 1 than version 1 on the same recordings, that is reported and version 1 stays in the app.
Placebo networks use the version 2 pipeline, with three different label shuffles.

# Amendment 2

Written on 27 December 2026, after every ECG result was known and before any EEG signal was opened or any EEG network was trained.
Seen so far: file headers, channel names, event lists and recording lengths. Already known from SeizeIT2: the heart-rate results in `results/brain_to_heart.json`.

## Why

NICE NG217 asks for a 12-lead ECG after a first suspected seizure (1.2.2) and for an EEG, if requested, ideally within 72 hours (1.2.7). It also says not to use EEG to exclude epilepsy (1.2.6).
The ECG networks, their weights and their limits stay frozen. A separate EEG reader is added beside them.

## Data

| Role | Data | People |
|---|---|---|
| Train 60%, tune 15%, internal test 25%, split by patient | SeizeIT2, wearable EEG, focal epilepsy | 125 patients, 883 seizures |
| External 1, opened once | Siena Scalp EEG, adults, Italy | 14 patients, 47 seizures listed |
| External 2, opened once | CHB-MIT, children and young adults, USA | 24 cases, 141 recordings with seizures |
| Boundary test, opened once, expected to be weak | Helsinki neonatal EEG | newborns, a group the reader is not built for |
| Heart rate and ECG alarm only | PhysioNet szdb, Siena ECG, Helsinki ECG | 7 recordings in szdb |

From each long recording, seizures with 5 minutes on both sides and randomly drawn seizure-free blocks are used, with a fixed random seed. Up to six one-hour seizure-free blocks are drawn per person in SeizeIT2, three in CHB-MIT and two in Siena, at least ten minutes from any listed seizure. Only 39 of 686 CHB-MIT recordings carry an ECG, so that set tests the EEG reader alone.

## EEG reader

Two channels: one behind or beside an ear, and one across the head. In scalp recordings these are T3 to T5 (or T4 to T6) and T3 to T4. Both sides are read and averaged. In 16 SeizeIT2 patients the device recorded both ears and no cross-head channel. There each ear is read alone, with the missing channel set to zero, and the network is trained with either channel dropped at random.
Signals are filtered from 0.5 to 40 Hz, resampled to 100 Hz, and cut into ten-second windows. A window counts as seizure when at least half of it lies inside an annotated seizure.
The alarm limit is set on the tuning patients at one false alarm an hour, then frozen. An alarm needs two windows in a row.

**Primary endpoint:** AUROC for seizure against seizure-free windows, reported separately in Siena and CHB-MIT, with 95% intervals from 1,000 bootstrap resamples by patient.
**Secondary:** the same in the internal test and in newborns, seizures caught, false alarms an hour, results by seizure type, and a placebo network trained on shuffled labels.

**Rule for the page:** the EEG reader joins the main verdict only if the lower end of the 95% interval is at least 0.70 in both Siena and CHB-MIT. Otherwise it is shown as experimental, with its results.

## Two organs, one answer

The verdict is a fixed table, not a trained model. Seizure pattern and quiet ECG: points toward an epileptic seizure. Quiet EEG and ECG red flag: check the heart first. Both: check both. Neither: unclear, epilepsy is not excluded.
No open dataset found here holds EEG during fainting. The table is therefore not tested for telling a seizure from a faint, and no such claim will be made.

## Brain to heart

One directed question: does peak heart rate rise more in seizures that spread to both sides of the brain than in other focal seizures? This was seen in SeizeIT2, so Siena is the check. The number of such seizures there is small, and the interval will be reported whatever it shows.
Exploratory: the delay from annotated EEG onset to a sustained rise of 10 beats a minute.
The frozen bedside ECG mode is run once on the ECG of seizures in Siena, szdb and Helsinki to count false alarms.

# Amendment 3

Written on 27 December 2026, after the first EEG network had been scored on tuning patients (AUROC between 0.78 and 0.80) and before the internal test, Siena, CHB-MIT or the newborn set had been scored.

The EEG reader may now be an ensemble of two kinds of model, both trained on the same 75 training patients:
1. The convolutional networks of amendment 2, in several seeds, with or without extra training on the quiet windows they get most wrong.
2. A gradient-boosted tree model on signal features (band power, line length, amplitude, sharpness, spectral shape, and agreement between channels). Each feature is also expressed against the middle value of the same recording, so a person is compared with themselves, and against the windows just before and after.

Tuning patients choose the members, their weights, the smoothing and the baseline correction. Many choices are compared there, so the tuning score is optimistic and will not be quoted as a result.
Because the baseline uses the whole recording, the reader works on a finished recording and is not a live alarm. The alarm rule, the endpoints, the open-once rule and the 0.70 bar for the page do not change.

# Amendment 4

Written on 27 December 2026, before the internal test, Siena, CHB-MIT or the newborn set had been scored.

The page shows which signal features moved the tree part of the EEG ensemble, as exact Shapley values. We test whether that explanation can be trusted.
1. In internal-test patients, take every window that lies at least half inside a marked seizure. Rank its features by Shapley value.
2. Replace the ten features that pushed most toward a seizure with that person's typical value (the middle value over the recording) and score the window again. Do the same with ten features drawn at random, 20 times.
3. The endpoint is the drop in score with the ranked features minus the drop with random features, averaged within each person. The 95% interval comes from resampling people.
4. If the lower end is not above zero, the page will say that the explanation failed this test.

This checks that the explanation is faithful to the model. It does not show that the model is right.

# Amendment 5: what happened

Written on 27 December 2026, after every EEG set had been opened once. Nothing was retrained or scored again.

- The bar was met: the lower end of the interval is 0.962 in Siena and 0.959 in CHB-MIT. The EEG reader joins the main verdict on the page.
- Siena lists 47 seizures and 44 could be used. In CHB-MIT, 181 seizures were used, and cases chb01 and chb21 count as one person.
- Only one Siena patient (PN10) had seizures that spread to both sides, and the heart rate could be read in one of them. The planned comparison by spread could not be made.
- Some Helsinki files were incomplete after the first download. They were fetched again before scoring.
- The first placebo network scored 0.72 on tuning patients. Its loss never left chance, but the code kept the best checkpoint, chosen with true labels. The code now keeps the last checkpoint. The shuffle was repeated with 12 seeds, and all 12 are reported in `results/eeg_placebo.json`.
- Two checks in `src/check_eeg.py` were added after opening. One compares seizures only with the minutes around them. The other scores a single simple feature, line length. They use saved scores and are not part of the plan.
