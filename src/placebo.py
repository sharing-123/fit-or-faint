"""Networks trained on shuffled labels, scored on the internal test set. Expect about 0.5."""
import json, numpy as np
from sklearn.metrics import roc_auc_score
from train import dev_split
from evaluate import nets, logits, boot
X, Y, S, G = dev_split(); te = np.where(S == 2)[0]; n = nets('placebo'); z = logits(n, X[te], '12')[:, 11]; y = Y[te, 11]
r = dict(auc=round(roc_auc_score(y, z), 4), ci=boot(y, z), n=len(te), networks=len(n)); json.dump(r, open('results/placebo.json', 'w'), indent=1); print(r)
