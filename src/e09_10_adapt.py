"""E9: unsupervised feature alignment between datasets (no target labels).
E10: self-training with pseudo-labels on the unlabelled target set.
Only cross-dataset tasks change; in-domain (IN) is unaffected by design."""
import sys
sys.path.insert(0, "/home/claude/rice_study")
from exp_lib import *
from sklearn.decomposition import PCA

bb = sys.argv[1] if len(sys.argv) > 1 else "efficientnet_b0"
F = features(bb)
out = {"backbone": bb}


def plain(Xs, ys, Xt, *_):
    return lr(0.1).fit(Xs, ys).predict(Xt)


def domain_std(Xs, ys, Xt, *_):
    """Standardise each dataset with its own mean/std (feature-level version of AdaBN)."""
    zs = (Xs - Xs.mean(0)) / (Xs.std(0) + 1e-6)
    zt = (Xt - Xt.mean(0)) / (Xt.std(0) + 1e-6)
    return lr(0.1).fit(zs, ys).predict(zt)


def coral(Xs, ys, Xt, *_):
    """CORAL (Sun et al. 2016): re-colour source features with the target covariance, in a 128-d PCA space."""
    pca = PCA(128, random_state=0).fit(np.concatenate([Xs, Xt]))
    S, Tt = pca.transform(Xs), pca.transform(Xt)
    S = (S - S.mean(0)); Tc = Tt - Tt.mean(0)
    cs = np.cov(S, rowvar=False) + np.eye(S.shape[1])
    ct = np.cov(Tc, rowvar=False) + np.eye(S.shape[1])

    def msqrt(c, inv=False):
        w, v = np.linalg.eigh(c)
        w = np.clip(w, 1e-6, None)
        return (v * (w ** (-0.5 if inv else 0.5))) @ v.T
    S2 = S @ msqrt(cs, inv=True) @ msqrt(ct)
    return lr(0.1).fit(S2, ys).predict(Tc)


def self_train(base_align):
    def fp(Xs, ys, Xt, *_):
        if base_align:
            Xs = (Xs - Xs.mean(0)) / (Xs.std(0) + 1e-6)
            Xt = (Xt - Xt.mean(0)) / (Xt.std(0) + 1e-6)
        clf = lr(0.1).fit(Xs, ys)
        for rnd, frac in enumerate([0.3, 0.5, 0.7]):
            P = clf.predict_proba(Xt)
            pred, conf = clf.classes_[P.argmax(1)], P.max(1)
            pick = []
            for c in clf.classes_:            # most confident share per predicted class, keeps classes balanced
                idx = np.where(pred == c)[0]
                if len(idx):
                    pick += list(idx[np.argsort(-conf[idx])[:max(1, int(frac * len(idx)))]])
            pick = np.array(pick)
            clf = lr(0.1).fit(np.concatenate([Xs, Xt[pick]]), np.concatenate([ys, pred[pick]]))
        return clf.predict(Xt)
    return fp


for name, fp in [("plain LR C=0.1", plain), ("per-dataset standardisation", domain_std), ("CORAL", coral)]:
    r = evaluate(F, fit_predict=fp, cross_only=True); show(f"E9 {name}", r); out[name] = r
for name, fp in [("self-training", self_train(False)), ("self-training + per-dataset std", self_train(True))]:
    r = evaluate(F, fit_predict=fp, cross_only=True); show(f"E10 {name}", r); out[name] = r
save("E09_10_adapt", out)
