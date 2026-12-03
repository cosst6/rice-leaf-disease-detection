"""Explainability study: heatmaps, leaf focus, background swap, sanity check. Writes xai/xai_results.json + tiles."""
import sys, json, os
sys.path.insert(0, "/home/claude/rice_study")
import numpy as np, torch, cv2
from PIL import Image
from scipy.stats import spearmanr
from xai_lib import *

OUT = "/home/claude/rice_study/xai"
os.makedirs(f"{OUT}/tiles", exist_ok=True)
rng = np.random.RandomState(0)
NAMES = {"eff": "EfficientNet-B0 (frozen)", "r50": "ResNet-50 (frozen)", "vit": "ViT-B/16 (frozen)", "ft": "EfficientNet-B0 (fine-tuned)"}


def make_models(setting, rand=None):
    return {"eff": Frozen("efficientnet_b0", setting, rand), "r50": Frozen("resnet50", setting, rand),
            "vit": Frozen("vit_base_patch16_224", setting, rand), "ft": FineTuned(setting, rand)}


def predict(M, im):
    with torch.no_grad():
        if isinstance(M, FineTuned):
            return int(M.m(to_tensor(im, M.bb)).argmax(1))
        if M.bb.startswith("vit"):
            f = M.m.forward_head(M.m.forward_features(to_tensor(im, M.bb)))
        else:
            f = M.m(to_tensor(im, M.bb))
        return int(M.head(f).argmax(1))


field_ims = [load_img(D["paths"][i]) for i in np.where(D["ds"] == "DS_field")[0]]


def swaps(im, m_full, k):
    """leaf pasted onto (a) a random field-photo crop, (b) flat grey."""
    W_, H_ = im.size
    r = np.random.RandomState(k)
    bg = field_ims[r.randint(len(field_ims))]
    s = max(W_ / bg.size[0], H_ / bg.size[1]) * r.uniform(1.0, 1.5)
    bgr = bg.resize((int(bg.size[0] * s) + 1, int(bg.size[1] * s) + 1))
    x0, y0 = r.randint(0, bgr.size[0] - W_ + 1), r.randint(0, bgr.size[1] - H_ + 1)
    a = np.asarray(im)
    field = np.where(m_full[..., None] > 0, a, np.asarray(bgr.crop((x0, y0, x0 + W_, y0 + H_))))
    grey = np.where(m_full[..., None] > 0, a, np.full_like(a, 128))
    return Image.fromarray(field.astype(np.uint8)), Image.fromarray(grey.astype(np.uint8))


def ci(v):
    v = np.asarray(v, float)
    b = [np.mean(v[rng.randint(0, len(v), len(v))]) for _ in range(1000)]
    return [float(np.mean(v)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


results = {}
heat_store = {}
for setting, cap in [("white", None), ("field", 250)]:
    tr, te = splits()[setting]
    if cap and len(te) > cap:
        te = np.sort(rng.choice(te, cap, replace=False))
    models = make_models(setting)
    rows = []
    for n, i in enumerate(te):
        im = load_img(D["paths"][i]); mk = mask224(im); mfull = leaf_mask(im)
        y = CLASSES.index(D["lab"][i])
        f_im, g_im = swaps(im, mfull, int(i))
        row = {"idx": int(i), "y": y}
        for k, M in models.items():
            cam, p, pr = M.explain(im)
            h = to224(cam)
            heat_store[(setting, k, int(i))] = h.astype(np.float16)
            st = leaf_stats(h, mk)
            row[k] = {**st, "pred": p, "conf": float(pr[p]), "pred_fieldbg": predict(M, f_im), "pred_greybg": predict(M, g_im)}
        rows.append(row)
        if n % 25 == 0:
            print(setting, n, len(te), flush=True)
    summ = {}
    for k in models:
        ok = np.array([r[k]["pred"] == r["y"] for r in rows])
        ratio = [r[k]["ratio"] for r in rows]
        summ[k] = {
            "n": len(rows), "acc": float(ok.mean()),
            "leaf_area": float(np.mean([r[k]["area"] for r in rows])),
            "leaf_share": ci([r[k]["share"] for r in rows]),
            "focus_ratio": ci(ratio),
            "focus_ratio_correct": ci(np.array(ratio)[ok]) if ok.any() else None,
            "focus_ratio_wrong": ci(np.array(ratio)[~ok]) if (~ok).any() else None,
            "pointing": float(np.mean([r[k]["point"] for r in rows])),
            "flip_fieldbg": float(np.mean([r[k]["pred_fieldbg"] != r[k]["pred"] for r in rows])),
            "flip_greybg": float(np.mean([r[k]["pred_greybg"] != r[k]["pred"] for r in rows])),
            "acc_fieldbg": float(np.mean([r[k]["pred_fieldbg"] == r["y"] for r in rows])),
            "acc_greybg": float(np.mean([r[k]["pred_greybg"] == r["y"] for r in rows])),
        }
        print(setting, NAMES[k], {a: (round(b, 3) if isinstance(b, float) else b) for a, b in summ[k].items()}, flush=True)
    results[setting] = {"summary": summ, "rows": rows}
    json.dump(results, open(f"{OUT}/xai_results.json", "w"), indent=0)
    np.savez_compressed(f"{OUT}/heat_{setting}.npz", **{f"{k}_{i}": v for (s, k, i), v in heat_store.items() if s == setting})

# ---------------------------------------------------------------- sanity check (Adebayo et al. 2018)
tr, te = splits()["white"]
sample = np.sort(rng.choice(te, 40, replace=False))
rand_models = make_models("white", rand=123)
san = {}
for k, M in rand_models.items():
    rho, rr = [], []
    for i in sample:
        im = load_img(D["paths"][i])
        h0 = heat_store[("white", k, int(i))].astype(np.float32)
        cam, p, _ = M.explain(im, cls=results["white"]["rows"][list(te).index(i)][k]["pred"])
        h1 = to224(cam)
        rho.append(spearmanr(cv2.resize(h0, (56, 56)).ravel(), cv2.resize(h1, (56, 56)).ravel())[0])
        rr.append(leaf_stats(h1, mask224(im))["ratio"])
    san[k] = {"spearman_vs_trained": ci(np.nan_to_num(rho)), "focus_ratio_random": ci(rr)}
    print("sanity", NAMES[k], san[k], flush=True)
results["sanity"] = san
json.dump(results, open(f"{OUT}/xai_results.json", "w"), indent=0)
print("done")
