"""Networks trained on shuffled labels, scored on the internal test set. Expect about 0.5."""
import json, numpy as np
from sklearn.metrics import roc_auc_score
from train import dev_split
from evaluate import nets, logits, boot, Q
X, Y, S, G = dev_split(); te = np.where(S == 2)[0]; n = nets('placebo'); y = Y[te, 11]
e = [round(roc_auc_score(y, logits([m], X[te], '12')[:, 11]), 4) for m in n]; r = dict(auc=round(float(np.mean(e)), 4), each=e, n=len(te), networks=len(n)); json.dump(r, open(f'results/placebo{Q}.json', 'w'), indent=1); print(r)
