"""Final: combine the winners (TTA features, 6-backbone concat, per-dataset standardisation, self-training)
and check whether gains over the baseline are larger than the noise (paired bootstrap, 2000 resamples)."""
import sys
sys.path.insert(0, "/home/claude/rice_study")
from exp_lib import *
from sklearn.preprocessing import normalize

sys.argv = [sys.argv[0]]
import importlib.util
spec = importlib.util.spec_from_file_location("ad", "/home/claude/rice_study/e09_10_adapt.py")
ad = importlib.util.module_from_spec(spec); spec.loader.exec_module(ad)   # reuses self_train / domain_std

lab = D["lab"]
F0 = features("efficientnet_b0")
Ftta = features("efficientnet_b0", tta=True)
cat = np.concatenate([normalize(features(b)) for b in BACKBONES], 1)
configs = {
    "baseline (E1)": (F0, None),
    "TTA + per-dataset std + self-training": (Ftta, ad.self_train(True)),
    "6-backbone concat + per-dataset std + self-training": (cat, ad.self_train(True)),
    "effb0 + per-dataset std + self-training": (F0, ad.self_train(True)),
}


def preds(F, fp):
    out = {}
    for name, (s, t) in bench_masks().items():
        si, ti = np.where(s)[0], np.where(t)[0]
        ti = ti[~np.isin(D["groups"][ti], D["groups"][si])]
        p = fp(F[si], lab[si], F[ti]) if fp else lr().fit(F[si], lab[si]).predict(F[ti])
        out[name] = (lab[ti], p)
    return out


P = {k: preds(*v) for k, v in configs.items()}
rng = np.random.RandomState(0)
res = {}
for k in configs:
    res[k] = {}
    for task, (y, p) in P[k].items():
        yb, pb = P["baseline (E1)"][task]
        assert (yb == y).all()
        d = []
        n = len(y)
        for _ in range(2000):
            i = rng.randint(0, n, n)
            d.append(np.mean(p[i] == y[i]) - np.mean(pb[i] == y[i]))
        lo, hi = np.percentile(d, [2.5, 97.5])
        res[k][task] = {**score(y, p), "gain_vs_base": float(np.mean(p == y) - np.mean(pb == y)),
                        "gain_ci95": [float(lo), float(hi)], "n_test": int(n)}
    res[k]["CROSS_MEAN_ACC"] = float(np.mean([res[k][t]["acc"] for t in P[k]]))
    print(k, {t: f"{100*res[k][t]['acc']:.1f} ({100*res[k][t]['gain_ci95'][0]:+.1f}..{100*res[k][t]['gain_ci95'][1]:+.1f})" for t in P[k]},
          f"mean {100*res[k]['CROSS_MEAN_ACC']:.1f}", flush=True)
save("E11_combo_bootstrap", res)
