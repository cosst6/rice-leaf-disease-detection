"""Fixed splits for the explainability study (all leak-free).
S1 'white'  : train on 80% of white-background groups, explain on the held-out 20% (same dataset).
S2 'field'  : train on all field photos, explain on white-background photos not shared with field (new dataset).
Both test sets have white backgrounds, so the leaf can be outlined and measured."""
import sys
sys.path.insert(0, "/home/claude/rice_study")
import numpy as np
from exp_lib import D, bench_masks
from sklearn.model_selection import StratifiedGroupKFold


def splits():
    ds, lab, g = D["ds"], D["lab"], D["groups"]
    w = np.where(ds == "DS_white")[0]
    tr, te = next(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(w, lab[w], g[w]))
    s, t = bench_masks()["F2W"]
    si, ti = np.where(s)[0], np.where(t)[0]
    ti = ti[~np.isin(g[ti], g[si])]
    return {"white": (w[tr], w[te]), "field": (si, ti)}


CLASSES = sorted(set(D["lab"][D["ds"] == "DS_white"]))
