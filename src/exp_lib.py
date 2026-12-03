"""Shared code for the 10 accuracy experiments.

Benchmarks (all leak-free: near-duplicate groups never cross a split, label-conflict groups dropped):
  IN    : Dhan-Shomadhan, all 5 diseases, white + field photos, grouped 5-fold CV
  W2F   : train on white-background photos, test on field photos (5 diseases)
  F2W   : train on field photos, test on white-background photos (5 diseases)
  TH2UCI / UCI2TH : 2 shared diseases (BLB, brown spot), thesis set <-> UCI India
"""
import csv, json, os, random, collections
import numpy as np

HERE = "/home/claude/rice_study"
W = "/tmp/claude-0/-home-claude/9c495f36-d69f-549b-93ce-66c312336918/scratchpad/weights/"
CACHE = f"{HERE}/cache"
os.makedirs(CACHE, exist_ok=True)
os.makedirs(f"{HERE}/results", exist_ok=True)

BACKBONES = {
    "efficientnet_b0": "efficientnet_b0_ra-3dd342df.pth",
    "efficientnet_b3": "efficientnet_b3_ra2-cf984f9c.pth",
    "resnet50": "resnet50_ram-a26f946b.pth",
    "densenet121": "densenet121_ra-50efcf5c.pth",
    "mobilenetv3_large_100": "mobilenetv3_large_100_ra-f55367f5.pth",
    "vit_base_patch16_224": "jx_vit_base_p16_224-80ecf9dd.pth",
}


def load_data():
    rows = list(csv.DictReader(open(f"{HERE}/manifest_pilot.csv")))
    groups = np.load(f"{HERE}/res_effb0/groups.npy")
    ds = np.array([r["dataset"] for r in rows]); lab = np.array([r["label"] for r in rows])
    paths = np.array([r["path"] for r in rows])
    bad = {g for g in set(groups) if len(set(lab[groups == g])) > 1}
    keep = (~np.isin(groups, list(bad))) & (ds != "TH_aug")
    return {"ds": ds[keep], "lab": lab[keep], "paths": paths[keep], "groups": groups[keep]}


D = load_data()


def model(name):
    import torch, timm
    m = timm.create_model(name, pretrained=False, num_classes=0)
    sd = torch.load(W + BACKBONES[name], map_location="cpu")
    sd = {k: v for k, v in sd.items() if not k.startswith(("classifier.", "fc.", "head."))}
    m.load_state_dict(sd, strict=False)
    return m.eval()


def load_img(path, max_side=300):
    from PIL import Image, ImageOps
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    w, h = im.size
    s = max_side / max(w, h)
    if s < 1:
        im = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BILINEAR)
    return im


def preprocess(im, size, mode):
    """mode: 'squash' (resize to square), 'pad' (keep aspect, pad grey), 'crop' (centre crop)."""
    from PIL import Image
    if mode == "squash":
        return im.resize((size, size), Image.BICUBIC)
    w, h = im.size
    if mode == "pad":
        s = size / max(w, h)
        im2 = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BICUBIC)
        canvas = Image.new("RGB", (size, size), (124, 116, 104))
        canvas.paste(im2, ((size - im2.size[0]) // 2, (size - im2.size[1]) // 2))
        return canvas
    if mode == "crop":
        s = size / min(w, h)
        im2 = im.resize((max(size, round(w * s)), max(size, round(h * s))), Image.BICUBIC)
        l, t = (im2.size[0] - size) // 2, (im2.size[1] - size) // 2
        return im2.crop((l, t, l + size, t + size))
    raise ValueError(mode)


def features(backbone, size=224, mode="squash", tta=False, transform=None, tag=""):
    """Frozen features for every image in D, cached. tta = average of 4 flips/rotation views."""
    key = f"{CACHE}/{backbone}_{size}_{mode}_{'tta' if tta else 'one'}{tag}.npy"
    if os.path.exists(key):
        return np.load(key)
    import torch
    m = model(backbone)
    cfg = m.pretrained_cfg
    mean = torch.tensor(cfg.get("mean", (0.485, 0.456, 0.406))).view(1, 3, 1, 1)
    std = torch.tensor(cfg.get("std", (0.229, 0.224, 0.225))).view(1, 3, 1, 1)
    torch.set_num_threads(2)
    out = []
    batch = []

    def run(b):
        x = torch.from_numpy(np.stack(b)).permute(0, 3, 1, 2).float() / 255.0
        x = (x - mean) / std
        with torch.no_grad():
            if not tta:
                return m(x).numpy()
            views = [x, torch.flip(x, [3]), torch.flip(x, [2]), torch.rot90(x, 1, [2, 3])]
            return np.mean([m(v).numpy() for v in views], 0)

    for p in D["paths"]:
        im = load_img(p)
        if transform:
            im = transform(im)
        batch.append(np.asarray(preprocess(im, size, mode), dtype=np.uint8))
        if len(batch) == 32:
            out.append(run(batch)); batch = []
    if batch:
        out.append(run(batch))
    F = np.concatenate(out).astype(np.float32)
    np.save(key, F)
    return F


# ---------------------------------------------------------------- classifiers
def lr(C=1.0):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000, class_weight="balanced"))


def score(y, p):
    from sklearn.metrics import f1_score
    return {"acc": float(np.mean(y == p)), "f1": float(f1_score(y, p, average="macro"))}


def folds(mask, k=5, seed=0):
    from sklearn.model_selection import StratifiedGroupKFold
    idx = np.where(mask)[0]
    sgk = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    for tr, te in sgk.split(idx, D["lab"][idx], D["groups"][idx]):
        yield idx[tr], idx[te]


def bench_masks():
    ds, lab = D["ds"], D["lab"]
    shared2 = np.isin(lab, ["bacterial_leaf_blight", "brown_spot"])
    return {
        "W2F": (ds == "DS_white", ds == "DS_field"),
        "F2W": (ds == "DS_field", ds == "DS_white"),
        "TH2UCI": ((ds == "TH") & shared2, (ds == "UCI") & shared2),
        "UCI2TH": ((ds == "UCI") & shared2, (ds == "TH") & shared2),
    }


def evaluate(F, clf_factory=lambda: lr(), fit_predict=None, cross_only=False):
    """Returns IN (grouped 5-fold CV on all Dhan-Shomadhan) + 4 cross-dataset scores.
    fit_predict(Xtr, ytr, Xte, src_idx, tgt_idx) -> predictions, to plug in custom methods."""
    lab = D["lab"]
    res = {}
    if not cross_only:
        ys, ps = [], []
        for tr, te in folds(np.isin(D["ds"], ["DS_white", "DS_field"])):
            if fit_predict:
                p = fit_predict(F[tr], lab[tr], F[te], tr, te)
            else:
                p = clf_factory().fit(F[tr], lab[tr]).predict(F[te])
            ys.append(lab[te]); ps.append(p)
        res["IN"] = score(np.concatenate(ys), np.concatenate(ps))
    for name, (s, t) in bench_masks().items():
        si, ti = np.where(s)[0], np.where(t)[0]
        ti = ti[~np.isin(D["groups"][ti], D["groups"][si])]
        if fit_predict:
            p = fit_predict(F[si], lab[si], F[ti], si, ti)
        else:
            p = clf_factory().fit(F[si], lab[si]).predict(F[ti])
        res[name] = score(lab[ti], p)
    res["CROSS_MEAN_ACC"] = float(np.mean([res[k]["acc"] for k in bench_masks()]))
    return res


def save(name, obj):
    json.dump(obj, open(f"{HERE}/results/{name}.json", "w"), indent=1)


def show(title, res):
    keys = [k for k in ["IN", "W2F", "F2W", "TH2UCI", "UCI2TH"] if k in res]
    print(f"{title:38s} " + " ".join(f"{k}={100*res[k]['acc']:5.1f}" for k in keys) + f"  crossMean={100*res['CROSS_MEAN_ACC']:5.1f}", flush=True)
