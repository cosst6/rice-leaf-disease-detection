"""E5: classifier heads, feature fusion across backbones, and probability ensembles (frozen features)."""
import sys
sys.path.insert(0, "/home/claude/rice_study")
from exp_lib import *
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.pipeline import make_pipeline

best_bb = sys.argv[1] if len(sys.argv) > 1 else "efficientnet_b0"
F = features(best_bb)
heads = {
    "LR C=0.01": lambda: lr(0.01), "LR C=0.1": lambda: lr(0.1), "LR C=1": lambda: lr(1), "LR C=10": lambda: lr(10),
    "linear SVM": lambda: make_pipeline(StandardScaler(), SVC(kernel="linear", C=0.05, class_weight="balanced")),
    "RBF SVM": lambda: make_pipeline(StandardScaler(), SVC(kernel="rbf", C=10, class_weight="balanced")),
    "kNN k=5 (cosine)": lambda: KNeighborsClassifier(5, metric="cosine"),
    "MLP 512": lambda: make_pipeline(StandardScaler(), MLPClassifier((512,), alpha=1e-2, max_iter=600, early_stopping=True, random_state=0)),
}
out = {"backbone": best_bb, "heads": {}}
for name, fac in heads.items():
    r = evaluate(F, fac); show(f"E5 head {name}", r); out["heads"][name] = r

# fusion: L2-normalise each backbone's features, concatenate
bbs = list(BACKBONES)
Fs = {b: features(b) for b in bbs}
cat = np.concatenate([normalize(Fs[b]) for b in bbs], 1)
r = evaluate(cat, lambda: lr(0.1)); show("E5 concat all 6 backbones", r); out["concat_all"] = r


def ensemble_fp(Xtr, ytr, Xte, tr, te):
    probs = None
    for b in bbs:
        c = lr(0.1).fit(Fs[b][tr], ytr)
        p = c.predict_proba(Fs[b][te])
        probs = p if probs is None else probs + p
    return c.classes_[probs.argmax(1)]


r = evaluate(np.zeros((len(D["lab"]), 1)), fit_predict=ensemble_fp); show("E5 prob-average ensemble of 6", r); out["ensemble_all"] = r
save("E05_heads_fusion", out)
