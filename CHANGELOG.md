# Changelog

## 1.0.0

First public release.

- ECG reader: three small networks look for eight findings that can mimic a seizure. AUROC 0.960 in Brazil and 0.941 in 11 hospitals in China, each opened once after the weights were frozen.
- EEG reader: an ensemble of six networks and five tree models. AUROC 0.985 in Siena and 0.975 in Boston. On a wearable it scored 0.886 and caught 47% of seizures, and it should not be used in newborns.
- Attack clock with weight-based doses from the 2016 American Epilepsy Society guideline, clinic steps with a referral letter, and paper-strip reading, in English and Indonesian.
- One HTML file holds the clock, the clinic steps and both readers, and works with no internet.
- The Python package reads the ECG only and needs numpy.

Research prototype. It is not a medical device and has not been tested in people with a first seizure.
