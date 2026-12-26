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
