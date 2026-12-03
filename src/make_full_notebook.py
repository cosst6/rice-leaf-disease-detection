"""Builds Rice_Leaf_Disease_Full_Pipeline.ipynb: the complete project (data, de-duplication, features,
accuracy experiments, fine-tuning, cross-dataset adaptation, explainability) in one Colab-ready notebook.
Usage: python3 make_full_notebook.py out.ipynb [--smoke]   (--smoke = tiny settings, only for testing the code)"""
import sys, nbformat as nbf

out = sys.argv[1]
SMOKE = "--smoke" in sys.argv
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))
EPOCHS = 1 if SMOKE else 12
XAI_CAPS = '("white", 12), ("field", 12)' if SMOKE else '("white", None), ("field", 250)'
SAN_N = 6 if SMOKE else 40

md(r"""
# Rice Leaf Disease Detection Across Datasets with Attention-Based Explainability

**Chirag Sinha · B.Tech CSE · Pandit Deendayal Energy University**

This notebook contains the complete computation behind the project report, in order:

| Part | What it does | Report |
|---|---|---|
| 1 | Download the public datasets and build one image list | Table 2 |
| 2 | Find near-duplicate photos (difference hash) and group them | Tables 7, 8 |
| 3 | Extract features with six ImageNet-pretrained models | Table 3 |
| 4 | Same-dataset accuracy: baseline, six models, test-time augmentation, feature fusion | Tables 9, 10 |
| 5 | Full fine-tuning of EfficientNet-B0 | Tables 10, 14 |
| 6 | Cross-dataset adaptation without labels, with a paired bootstrap | Tables 11, 12 |
| 7 | Explainability: Grad-CAM, ViT attention, leaf focus, background test, sanity check | Tables 13–16 |
| 8 | Check every key number against the report | — |

**How to run in Google Colab:** *Runtime → Run all*. The notebook downloads the data from GitHub and the
ImageNet weights through `timm`. Everything runs on the CPU (2 threads, as in the original run) and takes
about 1.5 hours; most of that is fine-tuning.

**Saved outputs:** the outputs below come from one complete run of this notebook from scratch on
23 November 2026 (CPU, 2 threads). Part 8 compares them with the numbers in the report.
""")

md("## 0. Setup")
code(r"""
import sys, os, time, json, csv, random, collections, subprocess, platform
IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "timm"], check=True)

import numpy as np, pandas as pd, torch, timm, sklearn, cv2, scipy
import torch.nn as nn
from torchvision import transforms as T
from PIL import Image, ImageOps
import matplotlib.pyplot as plt

torch.set_num_threads(2)            # same as the original run (results can shift slightly with other settings)
pd.set_option("display.precision", 1)
print("Python", platform.python_version(), "| PyTorch", torch.__version__, "| timm", timm.__version__,
      "| scikit-learn", sklearn.__version__, "| OpenCV", cv2.__version__)
print("CPU threads:", torch.get_num_threads(), "| Colab:", IN_COLAB)
""")
code(r"""
BASE = "/content/rice_project" if IN_COLAB else os.path.abspath("rice_project")
DATA, CACHE, OUT = f"{BASE}/data", f"{BASE}/cache", f"{BASE}/outputs"
for d in (DATA, CACHE, OUT, f"{OUT}/tiles"):
    os.makedirs(d, exist_ok=True)
# Optional: a folder that already holds the timm ImageNet weight files (.pth). Empty = download them.
WEIGHTS_DIR = os.environ.get("RICE_WEIGHTS", "")
print("Project folder:", BASE)
print("ImageNet weights:", "local copies in " + WEIGHTS_DIR if WEIGHTS_DIR else "downloaded by timm")
""")

md(r"""
## 1. Data

Three public sources on GitHub:

* **Dhan-Shomadhan** (Hossain et al., 2021, Bangladesh): 5 diseases, white-background and field photos.
  We use the inventory and 300-pixel thumbnails published in a public class-project repository; the
  full-resolution set is on Mendeley Data (doi: 10.17632/znsxdctwtt.1).
* **Thesis set** (aldrin233): 3 diseases. Its rotated copies (`TH_aug`) are kept only for the leakage demo.
* **UCI rice leaf diseases** (Shah et al., 2017, India): 3 diseases, 120 images (a GitHub copy of the UCI set).
""")
code(r"""
REPOS = {
    "jena-mari_435GROUPWORK": "https://github.com/jena-mari/435GROUPWORK.git",                 # Dhan-Shomadhan
    "aldrin233_RiceDiseases-DataSet": "https://github.com/aldrin233/RiceDiseases-DataSet.git",   # thesis set
    "PawarMukesh_RiceLeaf-Disease-Detector": "https://github.com/PawarMukesh/RiceLeaf-Disease-Detector.git",  # UCI copy
}
for name, url in REPOS.items():
    dst = f"{DATA}/{name}"
    if not os.path.exists(dst):
        subprocess.run(["git", "clone", "-q", "--depth", "1", url, dst], check=True)
    n = sum(len(f) for _, _, f in os.walk(dst))
    print(f"{name:40s} {n:5d} files")
""")
code(r"""
rows = []
# Dhan-Shomadhan: inventory order, white-background vs field photos as two domains
base = f"{DATA}/jena-mari_435GROUPWORK/Dhan-Shomadhan/preprocessing"
lab_map = {"brown_spot": "brown_spot", "rice_blast": "blast", "leaf_scald": "leaf_scald",
           "rice_tungro": "tungro", "sheath_blight": "sheath_blight"}
for r in csv.DictReader(open(f"{base}/inventory.csv")):
    p = f"{base}/thumbnails/{r['image_id']}.jpg"
    if os.path.exists(p):
        rows.append({"dataset": "DS_field" if r["background"] == "field" else "DS_white", "path": p, "label": lab_map[r["disease"]]})

# Thesis set: originals as TH; originals + rotated copies as TH_aug (leakage demo only).
th = f"{DATA}/aldrin233_RiceDiseases-DataSet"
TH_SUBS = {"Bacterial leaf blight": ["rotated", "orig"], "blast": ["Orig", "Rotated"], "brownspot": ["rotated", "orig"]}  # folder order of the original run
for folder, lab in [("Bacterial leaf blight", "bacterial_leaf_blight"), ("blast", "blast"), ("brownspot", "brown_spot")]:
    for sub in TH_SUBS[folder]:
        for f in sorted(os.listdir(f"{th}/{folder}/{sub}")):
            if f.lower().endswith((".jpg", ".jpeg", ".png")):
                p = f"{th}/{folder}/{sub}/{f}"
                if sub.lower() == "orig":
                    rows.append({"dataset": "TH", "path": p, "label": lab})
                rows.append({"dataset": "TH_aug", "path": p, "label": lab})

# UCI rice leaf diseases
u = f"{DATA}/PawarMukesh_RiceLeaf-Disease-Detector/bacterical disease"
for folder, lab in [("Bacterial leaf blight", "bacterial_leaf_blight"), ("Brown spot", "brown_spot"), ("Leaf smut", "leaf_smut")]:
    for f in sorted(os.listdir(f"{u}/{folder}")):
        if f.lower().endswith((".jpg", ".jpeg", ".png")):
            rows.append({"dataset": "UCI", "path": f"{u}/{folder}/{f}", "label": lab})

M = pd.DataFrame(rows)
M.to_csv(f"{OUT}/manifest.csv", index=False)
print(len(M), "images listed")
pd.crosstab(M["label"], M["dataset"], margins=True)
""")
code(r"""
def load_img(path, max_side=300):
    # Fix orientation and shrink the longer side to max_side, so every dataset has the same scale.
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    w, h = im.size
    s = max_side / max(w, h)
    if s < 1:
        im = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BILINEAR)
    return im

fig, axes = plt.subplots(1, 7, figsize=(14, 3.6))
show = [("DS_white", "blast"), ("DS_white", "brown_spot"), ("DS_white", "leaf_scald"), ("DS_white", "sheath_blight"),
        ("DS_white", "tungro"), ("UCI", "bacterial_leaf_blight"), ("UCI", "leaf_smut")]
for ax, (d, l) in zip(axes, show):
    ax.imshow(load_img(M[(M.dataset == d) & (M.label == l)].path.iloc[1])); ax.set_title(l.replace("_", " "), fontsize=10); ax.axis("off")
plt.suptitle("One example of each of the seven diseases"); plt.tight_layout(); plt.show()
""")

md(r"""
## 2. Near-duplicate photos

Each image is reduced to a 17 × 17 greyscale copy, and a 272-bit **difference hash** is computed for all
8 rotations and flips. Two photos are near-copies when they differ in at most 10% of the bits (τ = 27).
Near-copies are joined with **union-find**; a group never crosses a train/test split, and groups with
conflicting disease labels are removed.
""")
code(r"""
def dhash_vecs(paths, S=17):
    out = np.zeros((len(paths), 8, S * (S - 1)), dtype=np.int8)
    for i, p in enumerate(paths):
        g = np.asarray(load_img(p, 512).convert("L").resize((S, S), Image.BILINEAR), dtype=np.float32)
        variants = []
        for k in range(4):
            r = np.rot90(g, k)
            variants += [r, r[:, ::-1]]
        for j, v in enumerate(variants):
            out[i, j] = np.where(v[:, 1:] > v[:, :-1], 1, -1).reshape(-1)
    return out


def duplicate_groups(paths, max_frac=0.10):
    H = dhash_vecs(paths)
    n, bits = len(paths), H.shape[2]
    A = H[:, 0, :].astype(np.float32)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    thr = bits - 2 * max_frac * bits            # similarity >= thr  <=>  at most max_frac of bits differ
    for o in range(8):
        Q = H[:, o, :].astype(np.float32)
        for s in range(0, n, 256):
            ii, jj = np.where(Q[s:s + 256] @ A.T >= thr)
            for a_, b_ in zip(ii + s, jj):
                if a_ != b_:
                    ra, rb = find(a_), find(b_)
                    if ra != rb:
                        parent[ra] = rb
    roots = [find(i) for i in range(n)]
    remap = {r: k for k, r in enumerate(dict.fromkeys(roots))}
    return np.array([remap[r] for r in roots])


t0 = time.time()
ds_all, lab_all, paths_all = M.dataset.values, M.label.values, M.path.values
groups_all = duplicate_groups(list(paths_all))
print(f"hashed {len(paths_all)} images in {time.time() - t0:.0f} s")
dup = []
for d in ["DS_white", "DS_field", "TH", "UCI", "TH_aug"]:
    m = ds_all == d
    g = set(groups_all[m])
    conflict = sum(1 for x in g if len(set(lab_all[(groups_all == x) & m])) > 1)
    dup.append({"domain": d, "images": int(m.sum()), "distinct photos": len(g),
                "near-copy share (%)": 100 * (1 - len(g) / m.sum()), "label-conflict groups": conflict})
bad = {x for x in set(groups_all) if len(set(lab_all[groups_all == x])) > 1}
print("groups with conflicting labels (removed):", len(bad))
pd.DataFrame(dup).set_index("domain")
""")

md(r"""
### Pretrained models and feature extraction

Six ImageNet-pretrained networks from `timm` are used as frozen feature extractors (classification layer removed).
Images are resized to 224 × 224 and normalised with each model's own mean and standard deviation.
""")
code(r"""
TIMM = {  # model: (timm tag used for download, weight file of the original run)
    "efficientnet_b0": ("efficientnet_b0.ra_in1k", "efficientnet_b0_ra-3dd342df.pth"),
    "efficientnet_b3": ("efficientnet_b3.ra2_in1k", "efficientnet_b3_ra2-cf984f9c.pth"),
    "resnet50": ("resnet50.ram_in1k", "resnet50_ram-a26f946b.pth"),
    "densenet121": ("densenet121.ra_in1k", "densenet121_ra-50efcf5c.pth"),
    "mobilenetv3_large_100": ("mobilenetv3_large_100.ra_in1k", "mobilenetv3_large_100_ra-f55367f5.pth"),
    "vit_base_patch16_224": ("vit_base_patch16_224.orig_in21k_ft_in1k", "jx_vit_base_p16_224-80ecf9dd.pth"),
}
NICE = {"efficientnet_b0": "EfficientNet-B0", "efficientnet_b3": "EfficientNet-B3", "resnet50": "ResNet-50",
        "densenet121": "DenseNet-121", "mobilenetv3_large_100": "MobileNetV3-Large", "vit_base_patch16_224": "ViT-B/16"}


def model(name):
    tag, fname = TIMM[name]
    local = os.path.join(WEIGHTS_DIR, fname) if WEIGHTS_DIR else ""
    if local and os.path.exists(local):
        m = timm.create_model(name, pretrained=False, num_classes=0)
        sd = torch.load(local, map_location="cpu")
        m.load_state_dict({k: v for k, v in sd.items() if not k.startswith(("classifier.", "fc.", "head."))}, strict=False)
    else:
        m = timm.create_model(tag, pretrained=True, num_classes=0)
    return m.eval()


def extract(backbone, paths, tta=False, key=None):
    # Frozen features, cached as .npy. tta = average of 4 views (original, two flips, 90-degree rotation).
    key = key or f"{CACHE}/{backbone}_224_squash_{'tta' if tta else 'one'}.npy"
    if os.path.exists(key):
        return np.load(key)
    t0 = time.time()
    m = model(backbone)
    cfg = m.pretrained_cfg
    mean = torch.tensor(cfg.get("mean", (0.485, 0.456, 0.406))).view(1, 3, 1, 1)
    std = torch.tensor(cfg.get("std", (0.229, 0.224, 0.225))).view(1, 3, 1, 1)
    out, batch = [], []

    def run(b):
        x = (torch.from_numpy(np.stack(b)).permute(0, 3, 1, 2).float() / 255.0 - mean) / std
        with torch.no_grad():
            if not tta:
                return m(x).numpy()
            views = [x, torch.flip(x, [3]), torch.flip(x, [2]), torch.rot90(x, 1, [2, 3])]
            return np.mean([m(v).numpy() for v in views], 0)

    for p in paths:
        batch.append(np.asarray(load_img(p).resize((224, 224), Image.BICUBIC), dtype=np.uint8))
        if len(batch) == 32:
            out.append(run(batch)); batch = []
    if batch:
        out.append(run(batch))
    F = np.concatenate(out).astype(np.float32)
    np.save(key, F)
    print(f"  {NICE[backbone]:18s}{' + TTA' if tta else '':7s} {F.shape[0]} images x {F.shape[1]} features  ({time.time() - t0:.0f} s)")
    return F
""")

md(r"""
### Why grouping matters: random split vs grouped split

The thesis set with its rotated copies (552 images) is split 80/20 five times, once at random (copies of a
leaf can land on both sides) and once by near-copy group. Classifier: frozen EfficientNet-B0 features + logistic regression.
""")
code(r"""
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold


def lr(C=1.0, seed=None):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000, class_weight="balanced", random_state=seed))


def group_split(groups, labels, frac, rng):
    # Hold out about frac of the groups of each class.
    g_lab = {}
    for g, l in zip(groups, labels):
        g_lab.setdefault(g, []).append(l)
    by_cls = collections.defaultdict(list)
    for g, ls in g_lab.items():
        by_cls[collections.Counter(ls).most_common(1)[0][0]].append(g)
    held = set()
    for c, gs in by_cls.items():
        gs = sorted(gs); rng.shuffle(gs)
        held.update(gs[:max(1, int(round(frac * len(gs))))])
    return np.array([g in held for g in groups])


m_aug = ds_all == "TH_aug"
X = extract("efficientnet_b0", list(paths_all[m_aug]), key=f"{CACHE}/efficientnet_b0_TH_aug.npy")
y, g = lab_all[m_aug], groups_all[m_aug]
acc_group, acc_random = [], []
for rep in range(5):
    te = group_split(g, y, 0.2, random.Random(rep))
    acc_group.append(accuracy_score(y[te], lr(seed=rep).fit(X[~te], y[~te]).predict(X[te])))
    te2 = np.random.RandomState(rep).rand(len(y)) < 0.2
    acc_random.append(accuracy_score(y[te2], lr(seed=rep).fit(X[~te2], y[~te2]).predict(X[te2])))
leak = pd.DataFrame({"Random split": [100 * np.mean(acc_random)], "Grouped split": [100 * np.mean(acc_group)]}, index=["Accuracy (%)"])
leak["Difference (points)"] = leak["Random split"] - leak["Grouped split"]
leak
""")

md(r"""
### The clean benchmark

Rotated copies and label-conflict groups are removed. Benchmarks used below:

* **Same dataset (IN):** Dhan-Shomadhan, 5 diseases, white + field photos, stratified grouped 5-fold cross-validation.
* **New dataset:** White → Field and Field → White (5 diseases); Thesis → UCI and UCI → Thesis (the 2 shared diseases).
  Near-copies of training photos are removed from the test set.
""")
code(r"""
keep = (~np.isin(groups_all, list(bad))) & (ds_all != "TH_aug")
D = {"ds": ds_all[keep], "lab": lab_all[keep], "paths": paths_all[keep], "groups": groups_all[keep]}
print(len(D["lab"]), "images in the clean benchmark")
pd.crosstab(pd.Series(D["lab"], name="disease"), pd.Series(D["ds"], name="domain"), margins=True)
""")
code(r"""
print("Extracting features for", len(D["paths"]), "images ...")
FEAT = {bb: extract(bb, D["paths"]) for bb in TIMM}
FEAT_TTA = extract("efficientnet_b0", D["paths"], tta=True)
pd.DataFrame({"Model": [NICE[b] for b in TIMM],
              "Parameters (M)": [5.3, 12.2, 25.6, 8.0, 5.5, 86.6],
              "Feature length": [FEAT[b].shape[1] for b in TIMM]})
""")

md("## 4. Same-dataset accuracy")
code(r"""
def score(y, p):
    return {"acc": float(np.mean(y == p)), "f1": float(f1_score(y, p, average="macro"))}


def folds(mask, k=5, seed=0):
    idx = np.where(mask)[0]
    for tr, te in StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed).split(idx, D["lab"][idx], D["groups"][idx]):
        yield idx[tr], idx[te]


IN_MASK = np.isin(D["ds"], ["DS_white", "DS_field"])


def same_dataset(F, clf=lambda: lr()):
    ys, ps = [], []
    for tr, te in folds(IN_MASK):
        ps.append(clf().fit(F[tr], D["lab"][tr]).predict(F[te])); ys.append(D["lab"][te])
    return score(np.concatenate(ys), np.concatenate(ps))


def bench_masks():
    ds, lab = D["ds"], D["lab"]
    shared2 = np.isin(lab, ["bacterial_leaf_blight", "brown_spot"])
    return {"W2F": (ds == "DS_white", ds == "DS_field"), "F2W": (ds == "DS_field", ds == "DS_white"),
            "TH2UCI": ((ds == "TH") & shared2, (ds == "UCI") & shared2), "UCI2TH": ((ds == "UCI") & shared2, (ds == "TH") & shared2)}


def cross_split(name):
    s, t = bench_masks()[name]
    si, ti = np.where(s)[0], np.where(t)[0]
    return si, ti[~np.isin(D["groups"][ti], D["groups"][si])]


PAIRS = {"W2F": "White → field", "F2W": "Field → white", "TH2UCI": "Thesis → UCI", "UCI2TH": "UCI → thesis"}
print({PAIRS[k]: len(cross_split(k)[1]) for k in PAIRS}, "test images per pair")

R = {}
tab = []
for bb in TIMM:                                  # E1 baseline = EfficientNet-B0; E2 = all six
    R[f"E2_{bb}"] = r = same_dataset(FEAT[bb])
    tab.append({"Model": NICE[bb], "Accuracy (%)": 100 * r["acc"], "Macro-F1 (%)": 100 * r["f1"]})
pd.DataFrame(tab).set_index("Model")
""")
code(r"""
R["E1"] = R["E2_efficientnet_b0"]
R["E4_tta"] = same_dataset(FEAT_TTA)                                        # test-time augmentation
FUSED = np.concatenate([normalize(FEAT[b]) for b in TIMM], 1)               # E5: feature fusion (7,936 values)
R["E5_fusion"] = same_dataset(FUSED, lambda: lr(0.1))
pd.DataFrame([{"Method": n, "Accuracy (%)": 100 * R[k]["acc"], "Macro-F1 (%)": 100 * R[k]["f1"]} for n, k in
              [("E1 Baseline (EfficientNet-B0, frozen)", "E1"), ("E3 Test-time augmentation", "E4_tta"),
               ("E4 Feature fusion of six models", "E5_fusion")]]).set_index("Method")
""")

md(r"""
## 5. Fine-tuning EfficientNet-B0

All layers are trained for 12 epochs: AdamW (learning rate 3e-4 body, 2e-3 head, weight decay 1e-4), one-cycle
schedule, label smoothing 0.1, class-weighted loss, random flips. Same-dataset test = fold 0 of the grouped split.
""")
code(r"""
EPOCHS = __EPOCHS__
NORM = [T.ToTensor(), T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))]
TF_TRAIN = T.Compose([T.Resize((224, 224)), T.RandomHorizontalFlip(), T.RandomVerticalFlip()] + NORM)
TF_TEST = T.Compose([T.Resize((224, 224))] + NORM)
IMGS = [load_img(p) for p in D["paths"]]
lab = D["lab"]


def fine_tune(tr, classes, epochs=EPOCHS, log=True):
    ci = {c: i for i, c in enumerate(classes)}
    m = model("efficientnet_b0"); m.reset_classifier(len(classes)); m.train()
    head = [p for n, p in m.named_parameters() if n.startswith("classifier")]
    body = [p for n, p in m.named_parameters() if not n.startswith("classifier")]
    opt = torch.optim.AdamW([{"params": body, "lr": 3e-4}, {"params": head, "lr": 2e-3}], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[3e-4, 2e-3], total_steps=epochs * int(np.ceil(len(tr) / 32)), pct_start=0.15)
    cnt = collections.Counter(lab[tr])
    w = torch.tensor([len(tr) / (len(classes) * cnt[c]) for c in classes], dtype=torch.float32)
    lossf = nn.CrossEntropyLoss(weight=w, label_smoothing=0.1)
    t0 = time.time()
    for ep in range(epochs):
        order, losses = np.random.RandomState(ep).permutation(tr), []
        for b in range(0, len(order), 32):
            idx = order[b:b + 32]
            x = torch.stack([TF_TRAIN(IMGS[i]) for i in idx]); y = torch.tensor([ci[lab[i]] for i in idx])
            opt.zero_grad(); loss = lossf(m(x), y); loss.backward(); opt.step(); sched.step()
            losses.append(loss.item())
        if log:
            print(f"    epoch {ep + 1:2d}/{epochs}  training loss {np.mean(losses):.3f}  ({(time.time() - t0) / 60:.1f} min)", flush=True)
    return m.eval()


def predict_ft(m, te, classes):
    with torch.no_grad():
        return np.concatenate([np.array(classes)[m(torch.stack([TF_TEST(IMGS[i]) for i in te[b:b + 64]])).argmax(1).numpy()]
                               for b in range(0, len(te), 64)])


tasks = {"Same dataset (fold 0)": next(folds(IN_MASK)), "White → field": cross_split("W2F"), "Field → white": cross_split("F2W")}
F0 = FEAT["efficientnet_b0"]
FT = {}
for name, (tr, te) in tasks.items():          # frozen-feature reference on identical splits
    FT[name] = {"frozen": score(lab[te], lr().fit(F0[tr], lab[tr]).predict(F0[te]))}
torch.manual_seed(0)
for name, (tr, te) in tasks.items():
    classes = sorted(set(lab[tr]))
    print(f"Fine-tuning for: {name}  ({len(tr)} training images)", flush=True)
    m = fine_tune(tr, classes)
    FT[name]["fine-tuned"] = r = score(lab[te], predict_ft(m, te, classes))
    print(f"  accuracy {100 * r['acc']:.1f}%, macro-F1 {100 * r['f1']:.1f}%", flush=True)
R["E5_ft_in"] = FT["Same dataset (fold 0)"]["fine-tuned"]
pd.DataFrame({k: {"Frozen EfficientNet-B0 (%)": 100 * v["frozen"]["acc"], "Fine-tuned EfficientNet-B0 (%)": 100 * v["fine-tuned"]["acc"]}
              for k, v in FT.items()}).T
""")
code(r"""
same = pd.DataFrame({"Accuracy (%)": [100 * R["E1"]["acc"], 100 * R["E4_tta"]["acc"], 100 * R["E5_fusion"]["acc"], 100 * R["E5_ft_in"]["acc"]]},
                    index=["Baseline", "+ Test-time aug.", "+ Feature fusion", "Fine-tuned*"])
ax = same.plot.bar(legend=False, color=["#8FA9BC", "#456A82", "#18324B", "#F2D44E"], figsize=(6, 3.6), rot=0)
for p_ in ax.patches:
    ax.annotate(f"{p_.get_height():.1f}", (p_.get_x() + p_.get_width() / 2, p_.get_height() + 0.8), ha="center")
ax.set_ylim(0, 92); ax.set_ylabel("Accuracy (%)"); ax.set_title("Same-dataset accuracy (* one grouped fold)")
plt.tight_layout(); plt.show()
""")

md(r"""
## 6. Cross-dataset adaptation without labels

* **Per-dataset standardisation:** centre and scale each dataset's features with its own statistics (feature-level AdaBN).
* **Self-training:** add the most confident 30%, 50% and 70% of the new dataset's predictions per class as pseudo-labels.
* **Proposed pipeline:** feature fusion + per-dataset standardisation + self-training.
""")
code(r"""
def plain(Xs, ys, Xt):
    return lr(0.1).fit(Xs, ys).predict(Xt)


def domain_std(Xs, ys, Xt):
    zs = (Xs - Xs.mean(0)) / (Xs.std(0) + 1e-6); zt = (Xt - Xt.mean(0)) / (Xt.std(0) + 1e-6)
    return lr(0.1).fit(zs, ys).predict(zt)


def self_train(base_align):
    def fp(Xs, ys, Xt):
        if base_align:
            Xs = (Xs - Xs.mean(0)) / (Xs.std(0) + 1e-6); Xt = (Xt - Xt.mean(0)) / (Xt.std(0) + 1e-6)
        clf = lr(0.1).fit(Xs, ys)
        for frac in [0.3, 0.5, 0.7]:
            P = clf.predict_proba(Xt)
            pred, conf = clf.classes_[P.argmax(1)], P.max(1)
            pick = []
            for c in clf.classes_:                   # most confident share of each predicted class
                idx = np.where(pred == c)[0]
                if len(idx):
                    pick += list(idx[np.argsort(-conf[idx])[:max(1, int(frac * len(idx)))]])
            pick = np.array(pick)
            clf = lr(0.1).fit(np.concatenate([Xs, Xt[pick]]), np.concatenate([ys, pred[pick]]))
        return clf.predict(Xt)
    return fp


def cross(F, fp):
    res = {}
    for k in PAIRS:
        si, ti = cross_split(k)
        res[k] = score(lab[ti], fp(F[si], lab[si], F[ti]))
    res["mean"] = float(np.mean([res[k]["acc"] for k in PAIRS]))
    return res


ADAPT = {"No adaptation (C = 0.1)": cross(F0, plain), "Per-dataset standardisation": cross(F0, domain_std),
         "Self-training": cross(F0, self_train(False)), "Standardisation + self-training": cross(F0, self_train(True))}
pd.DataFrame({n: {**{PAIRS[k]: 100 * r[k]["acc"] for k in PAIRS}, "Mean": 100 * r["mean"]} for n, r in ADAPT.items()}).T
""")
code(r"""
def preds(F, fp):
    out = {}
    for k in PAIRS:
        si, ti = cross_split(k)
        out[k] = (lab[ti], fp(F[si], lab[si], F[ti]) if fp else lr().fit(F[si], lab[si]).predict(F[ti]))
    return out


configs = {"Baseline (E1)": (F0, None),
           "TTA + standardisation + self-training": (FEAT_TTA, self_train(True)),
           "Proposed: fusion + standardisation + self-training": (FUSED, self_train(True)),
           "EfficientNet-B0 + standardisation + self-training": (F0, self_train(True))}
P = {k: preds(*v) for k, v in configs.items()}
rng = np.random.RandomState(0)
BOOT = {}
for k in configs:                                   # paired bootstrap of the gain over the baseline, 2,000 resamples
    BOOT[k] = {}
    for t, (y, p) in P[k].items():
        yb, pb = P["Baseline (E1)"][t]
        n = len(y); d = []
        for _ in range(2000):
            i = rng.randint(0, n, n)
            d.append(np.mean(p[i] == y[i]) - np.mean(pb[i] == y[i]))
        lo, hi = np.percentile(d, [2.5, 97.5])
        BOOT[k][t] = {**score(y, p), "base": float(np.mean(pb == y)), "gain": float(np.mean(p == y) - np.mean(pb == y)), "ci": (lo, hi), "n": n}
    BOOT[k]["mean"] = float(np.mean([BOOT[k][t]["acc"] for t in PAIRS]))

prop = BOOT["Proposed: fusion + standardisation + self-training"]
pair_tab = pd.DataFrame([{"Train → test": PAIRS[t], "Test images": prop[t]["n"], "Baseline (%)": 100 * prop[t]["base"],
                          "Proposed (%)": 100 * prop[t]["acc"], "Gain (points)": 100 * prop[t]["gain"],
                          "95% interval of gain": f"{100 * prop[t]['ci'][0]:+.1f} to {100 * prop[t]['ci'][1]:+.1f}"} for t in PAIRS]).set_index("Train → test")
print(f"Mean accuracy on new datasets: baseline {100 * BOOT['Baseline (E1)']['mean']:.1f}%  ->  proposed {100 * prop['mean']:.1f}%")
pair_tab
""")
code(r"""
x = np.arange(4)
fig, ax = plt.subplots(figsize=(7, 3.6))
b1 = ax.bar(x - 0.2, [100 * prop[t]["base"] for t in PAIRS], 0.4, label="Baseline", color="#8FA9BC")
b2 = ax.bar(x + 0.2, [100 * prop[t]["acc"] for t in PAIRS], 0.4, label="Proposed pipeline", color="#18324B")
for b in list(b1) + list(b2):
    ax.annotate(f"{b.get_height():.1f}", (b.get_x() + b.get_width() / 2, b.get_height() + 1), ha="center", fontsize=9)
ax.set_xticks(x, list(PAIRS.values())); ax.set_ylim(0, 110); ax.set_ylabel("Accuracy (%)"); ax.legend(loc="upper left")
ax.set_title("Accuracy on a new dataset"); plt.tight_layout(); plt.show()
""")

md(r"""
## 7. Explainability

Two leak-free settings, both tested on white-background photos so the leaf can be outlined:

* **Same dataset:** train on 80% of white-background groups, explain the other 20% (137 images).
* **New dataset:** train on field photos, explain 250 white-background photos.

Models: frozen EfficientNet-B0, ResNet-50 and ViT-B/16 (each with its logistic-regression head rebuilt in PyTorch),
and a fine-tuned EfficientNet-B0 trained for each setting.
""")
code(r"""
def xai_splits():
    ds, g = D["ds"], D["groups"]
    w = np.where(ds == "DS_white")[0]
    tr, te = next(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(w, lab[w], g[w]))
    si, ti = cross_split("F2W")
    return {"white": (w[tr], w[te]), "field": (si, ti)}


SPLITS = xai_splits()
CLASSES = sorted(set(lab[D["ds"] == "DS_white"]))
FT_XAI = {}
for setting in ["white", "field"]:
    tr, te = SPLITS[setting]
    torch.manual_seed(0)
    print(f"Fine-tuning EfficientNet-B0 for the '{setting}' setting ({len(tr)} training images)", flush=True)
    m = fine_tune(tr, CLASSES)
    torch.save(m.state_dict(), f"{OUT}/ft_{setting}.pt")
    FT_XAI[setting] = score(lab[te], predict_ft(m, te, CLASSES))
print("saved fine-tuned weights to", OUT)
""")
code(r"""
MEAN = torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
STD = torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)
VIT_MEAN = torch.tensor((0.5, 0.5, 0.5)).view(1, 3, 1, 1)


def to_tensor(im, bb):
    x = torch.from_numpy(np.asarray(im.resize((224, 224), Image.BICUBIC), dtype=np.float32) / 255.0).permute(2, 0, 1)[None]
    return (x - VIT_MEAN) / VIT_MEAN if bb.startswith("vit") else (x - MEAN) / STD


class Frozen:
    # ImageNet backbone + the scikit-learn logistic-regression head, rebuilt in torch so gradients reach the image.
    def __init__(self, bb, setting, random_backbone=None):
        self.bb = bb
        tr, _ = SPLITS[setting]
        clf = lr().fit(FEAT[bb][tr], lab[tr]); assert list(clf.classes_) == CLASSES
        sc, lg = clf.named_steps["standardscaler"], clf.named_steps["logisticregression"]
        self.mu, self.sd = torch.tensor(sc.mean_, dtype=torch.float32), torch.tensor(sc.scale_, dtype=torch.float32)
        self.W, self.b = torch.tensor(lg.coef_, dtype=torch.float32), torch.tensor(lg.intercept_, dtype=torch.float32)
        if random_backbone is None:
            self.m = model(bb)
        else:                                           # sanity check: same head, random backbone weights
            torch.manual_seed(random_backbone)
            self.m = timm.create_model(bb, pretrained=False, num_classes=0).eval()
        if bb.startswith("vit"):
            for blk in self.m.blocks:
                blk.attn.fused_attn = False

    def head(self, f):
        return ((f - self.mu) / self.sd) @ self.W.T + self.b

    def explain(self, im, cls=None):
        x = to_tensor(im, self.bb)
        if self.bb.startswith("vit"):
            return vit_attention(self.m, self.head, x, cls)
        return gradcam(self.m.forward_features(x), lambda a: self.head(a.mean((2, 3))), cls)


class FineTuned:
    def __init__(self, setting, random_backbone=None):
        self.bb = "efficientnet_b0"
        self.m = timm.create_model("efficientnet_b0", pretrained=False, num_classes=len(CLASSES))
        sd = torch.load(f"{OUT}/ft_{setting}.pt", map_location="cpu")
        if random_backbone is None:
            self.m.load_state_dict(sd)
        else:
            torch.manual_seed(random_backbone)
            self.m.load_state_dict({k: v for k, v in sd.items() if k.startswith("classifier")}, strict=False)
        self.m.eval()

    def explain(self, im, cls=None):
        return gradcam(self.m.forward_features(to_tensor(im, self.bb)), self.m.forward_head, cls)


def gradcam(A, head_fn, cls):
    # Grad-CAM (Selvaraju et al., 2017): weight each map of the last conv layer by its mean gradient.
    A = A.detach().requires_grad_(True)
    logits = head_fn(A)
    p = int(logits.argmax(1)) if cls is None else cls
    logits[0, p].backward()
    cam = torch.relu((A.grad.mean((2, 3), keepdim=True) * A).sum(1))[0].detach().numpy()
    return cam, p, torch.softmax(logits, 1)[0].detach().numpy()


def vit_attention(m, head_fn, x, cls):
    # Gradient-weighted attention rollout (Chefer et al., 2021) over the 12 transformer blocks.
    attns = []
    def keep(mod, inp, out):
        out.retain_grad(); attns.append(out)
    hooks = [blk.attn.attn_drop.register_forward_hook(keep) for blk in m.blocks]
    try:
        logits = head_fn(m.forward_head(m.forward_features(x.requires_grad_(True))))
        p = int(logits.argmax(1)) if cls is None else cls
        logits[0, p].backward()
    finally:
        for h in hooks:
            h.remove()
    Tn = attns[0].shape[-1]
    Rr = torch.eye(Tn)
    for a in attns:
        Rr = Rr + (a.grad * a)[0].clamp(min=0).mean(0) @ Rr
    gsz = int(round((Tn - 1) ** 0.5))
    return Rr[0, 1:].reshape(gsz, gsz).detach().numpy(), p, torch.softmax(logits, 1)[0].detach().numpy()


def leaf_mask(im):
    hsv = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2HSV)
    mk = ((hsv[..., 1] > 50) & (hsv[..., 2] > 40)).astype(np.uint8)
    mk = cv2.morphologyEx(mk, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return cv2.morphologyEx(mk, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))


def to224(cam):
    h = cv2.resize(cam.astype(np.float32), (224, 224), interpolation=cv2.INTER_LINEAR)
    h = h - h.min()
    return h / (h.max() + 1e-12)


def mask224(im):
    return cv2.resize(leaf_mask(im), (224, 224), interpolation=cv2.INTER_NEAREST)


def leaf_stats(h, mk):
    # Leaf focus = share of heat on the leaf / share of the image the leaf covers (1 = no focus).
    # Pointing = the hottest pixel lies on the leaf (5-pixel tolerance).
    share, area = float((h * mk).sum() / (h.sum() + 1e-12)), float(mk.mean())
    yy, xx = np.unravel_index(np.argmax(h), h.shape)
    return {"share": share, "area": area, "ratio": share / max(area, 1e-6), "point": bool(cv2.dilate(mk, np.ones((11, 11), np.uint8))[yy, xx])}

print("explainability functions ready")
""")
code(r"""
from scipy.stats import spearmanr
rng = np.random.RandomState(0)
KEYS = {"eff": "EfficientNet-B0 (frozen)", "r50": "ResNet-50 (frozen)", "vit": "ViT-B/16 (frozen)", "ft": "EfficientNet-B0 (fine-tuned)"}


def make_models(setting, rand=None):
    return {"eff": Frozen("efficientnet_b0", setting, rand), "r50": Frozen("resnet50", setting, rand),
            "vit": Frozen("vit_base_patch16_224", setting, rand), "ft": FineTuned(setting, rand)}


def predict(Mo, im):
    with torch.no_grad():
        if isinstance(Mo, FineTuned):
            return int(Mo.m(to_tensor(im, Mo.bb)).argmax(1))
        f = Mo.m.forward_head(Mo.m.forward_features(to_tensor(im, Mo.bb))) if Mo.bb.startswith("vit") else Mo.m(to_tensor(im, Mo.bb))
        return int(Mo.head(f).argmax(1))


field_ims = [load_img(D["paths"][i]) for i in np.where(D["ds"] == "DS_field")[0]]


def swaps(im, m_full, k):
    # Background test: the leaf pasted onto (a) a random field-photo crop and (b) flat grey.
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


XAI, HEAT = {}, {}
for setting, cap in [__XAI_CAPS__]:
    tr, te = SPLITS[setting]
    if cap and len(te) > cap:
        te = np.sort(rng.choice(te, cap, replace=False))
    models = make_models(setting)
    rows, t0 = [], time.time()
    for n, i in enumerate(te):
        im = load_img(D["paths"][i]); mk = mask224(im); mfull = leaf_mask(im)
        y = CLASSES.index(lab[i])
        f_im, g_im = swaps(im, mfull, int(i))
        row = {"idx": int(i), "y": y}
        for k, Mo in models.items():
            cam, p, pr = Mo.explain(im)
            h = to224(cam)
            HEAT[(setting, k, int(i))] = h.astype(np.float16)
            row[k] = {**leaf_stats(h, mk), "pred": p, "conf": float(pr[p]), "pred_fieldbg": predict(Mo, f_im), "pred_greybg": predict(Mo, g_im)}
        rows.append(row)
    summ = {}
    for k in models:
        ok = np.array([r[k]["pred"] == r["y"] for r in rows])
        summ[k] = {"n": len(rows), "acc": float(ok.mean()), "leaf_area": float(np.mean([r[k]["area"] for r in rows])),
                   "focus_ratio": ci([r[k]["ratio"] for r in rows]), "pointing": float(np.mean([r[k]["point"] for r in rows])),
                   "flip_greybg": float(np.mean([r[k]["pred_greybg"] != r[k]["pred"] for r in rows])),
                   "flip_fieldbg": float(np.mean([r[k]["pred_fieldbg"] != r[k]["pred"] for r in rows]))}
    XAI[setting] = {"summary": summ, "rows": rows}
    print(f"{setting}: explained {len(rows)} images with 4 models in {(time.time() - t0) / 60:.1f} min; leaf covers {100 * summ['eff']['leaf_area']:.1f}% of the image")
json.dump(XAI, open(f"{OUT}/xai_results.json", "w"))

sw, sf = XAI["white"]["summary"], XAI["field"]["summary"]
pd.DataFrame({KEYS[k]: {"Accuracy, same (%)": 100 * sw[k]["acc"], "Leaf focus, same (×)": sw[k]["focus_ratio"][0],
                        "Pointing, same (%)": 100 * sw[k]["pointing"], "Leaf focus, new (×)": sf[k]["focus_ratio"][0],
                        "Pointing, new (%)": 100 * sf[k]["pointing"]} for k in KEYS}).T.round(2)
""")
code(r"""
pd.DataFrame({KEYS[k]: {"Accuracy (%)": 100 * sw[k]["acc"], "Changed with grey background (%)": 100 * sw[k]["flip_greybg"],
                        "Changed with field background (%)": 100 * sw[k]["flip_fieldbg"]} for k in KEYS}).T
""")
code(r"""
# Sanity check (Adebayo et al., 2018): same heads, random backbone weights, heatmaps recomputed on 40 images
te_w = np.array([r["idx"] for r in XAI["white"]["rows"]])
pred_of = {r["idx"]: r for r in XAI["white"]["rows"]}
sample = np.sort(rng.choice(te_w, __SAN_N__, replace=False))
rand_models = make_models("white", rand=123)
SAN = {}
for k, Mo in rand_models.items():
    rho, rr = [], []
    for i in sample:
        im = load_img(D["paths"][i])
        h0 = HEAT[("white", k, int(i))].astype(np.float32)
        h1 = to224(Mo.explain(im, cls=pred_of[int(i)][k]["pred"])[0])
        rho.append(spearmanr(cv2.resize(h0, (56, 56)).ravel(), cv2.resize(h1, (56, 56)).ravel())[0])
        rr.append(leaf_stats(h1, mask224(im))["ratio"])
    SAN[k] = {"spearman": ci(np.nan_to_num(rho)), "focus_random": ci(rr)}
pd.DataFrame({KEYS[k]: {"Leaf focus, trained (×)": sw[k]["focus_ratio"][0], "Leaf focus, random weights (×)": SAN[k]["focus_random"][0],
                        "Rank correlation with trained map": SAN[k]["spearman"][0]} for k in KEYS}).T.round(2)
""")
code(r"""
def overlay(im, h, mask=None, S=200):
    base = np.asarray(im.resize((S, S), Image.BICUBIC)).astype(np.float32)
    hc = cv2.resize(h.astype(np.float32), (S, S))
    col = cv2.applyColorMap((hc * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)[..., ::-1].astype(np.float32)
    a = (0.25 + 0.6 * hc)[..., None]
    out = np.ascontiguousarray(np.clip(base * (1 - a) + col * a, 0, 255).astype(np.uint8))
    if mask is not None:
        cs, _ = cv2.findContours(cv2.resize(mask, (S, S), interpolation=cv2.INTER_NEAREST), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cs, -1, (120, 230, 255), 1)
    return out


def pick(setting, want):
    chosen = []
    for cls, rule in want:
        c = [r for r in XAI[setting]["rows"] if CLASSES[r["y"]] == cls and rule(r)]
        if c:
            chosen.append(max(c, key=lambda r: r["vit"]["ratio"]))
    return chosen


ex = [("Same dataset", "white", r) for r in pick("white", [(c, lambda r: sum(r[k]["pred"] == r["y"] for k in KEYS) >= 3) for c in ["brown_spot", "blast", "leaf_scald"]])]
ex += [("New dataset", "field", r) for r in pick("field", [(c, lambda r: r["ft"]["pred"] != r["y"] and r["ft"]["ratio"] < 0.7) for c in ["sheath_blight", "tungro"]])]
fig, axes = plt.subplots(len(ex), 5, figsize=(12, 2.5 * len(ex)), squeeze=False)
for row, (title, setting, r) in zip(axes, ex):
    im = load_img(D["paths"][r["idx"]]); mk = leaf_mask(im)
    Image.fromarray(np.asarray(im.resize((200, 200), Image.BICUBIC))).save(f"{OUT}/tiles/{setting}_{r['idx']}_photo.jpg")
    row[0].imshow(im.resize((200, 200))); row[0].set_ylabel(f"{title}\n{CLASSES[r['y']].replace('_', ' ')}", fontsize=10)
    for ax, k in zip(row[1:], KEYS):
        ov = overlay(im, HEAT[(setting, k, r["idx"])].astype(np.float32), mk)
        Image.fromarray(ov).save(f"{OUT}/tiles/{setting}_{r['idx']}_{k}.jpg")
        ax.imshow(ov); ax.set_title(f"{KEYS[k].split(' (')[0]}{' (FT)' if k == 'ft' else ''}\nfocus {r[k]['ratio']:.2f}×", fontsize=9)
    for ax in row:
        ax.set_xticks([]); ax.set_yticks([])
axes[0][0].set_title("Photo", fontsize=9)
plt.suptitle("Heatmaps (bright = attention; blue line = leaf outline)"); plt.tight_layout(); plt.show()
""")

md("## 8. Check against the report")
code(r"""
pp = lambda v: round(100 * v, 1)
checks = [
    ("Near-copy share, Dhan-Shomadhan white (%)", pp(1 - dup[0]["distinct photos"] / dup[0]["images"]), 9.4),
    ("Images in clean benchmark", len(D["lab"]), 1413),
    ("Leakage demo: random split (%)", pp(np.mean(acc_random)), 98.7),
    ("Leakage demo: grouped split (%)", pp(np.mean(acc_group)), 93.9),
    ("Baseline, same dataset (%)", pp(R["E1"]["acc"]), 67.2),
    ("ViT-B/16 frozen, same dataset (%)", pp(R["E2_vit_base_patch16_224"]["acc"]), 65.3),
    ("Test-time augmentation (%)", pp(R["E4_tta"]["acc"]), 71.3),
    ("Feature fusion of six models (%)", pp(R["E5_fusion"]["acc"]), 74.6),
    ("Frozen EfficientNet-B0, fold 0 (%)", pp(FT["Same dataset (fold 0)"]["frozen"]["acc"]), 70.7),
    ("Fine-tuned EfficientNet-B0, fold 0 (%)", pp(R["E5_ft_in"]["acc"]), 81.5),
    ("Fine-tuned, white → field (%)", pp(FT["White → field"]["fine-tuned"]["acc"]), 21.1),
    ("Fine-tuned, field → white (%)", pp(FT["Field → white"]["fine-tuned"]["acc"]), 23.1),
    ("New datasets, no adaptation, mean (%)", pp(ADAPT["No adaptation (C = 0.1)"]["mean"]), 53.7),
    ("Per-dataset standardisation, mean (%)", pp(ADAPT["Per-dataset standardisation"]["mean"]), 63.3),
    ("Self-training, mean (%)", pp(ADAPT["Self-training"]["mean"]), 64.6),
    ("Standardisation + self-training, mean (%)", pp(ADAPT["Standardisation + self-training"]["mean"]), 66.3),
    ("Proposed pipeline, mean (%)", pp(prop["mean"]), 69.4),
    ("Baseline (E1), new datasets mean (%)", pp(BOOT["Baseline (E1)"]["mean"]), 53.7),
    ("Gain interval, white → field (low, points)", pp(prop["W2F"]["ci"][0]), 9.8),
    ("ViT-B/16 leaf focus, same dataset (×)", round(sw["vit"]["focus_ratio"][0], 2), 3.36),
    ("ViT-B/16 pointing, same dataset (%)", pp(sw["vit"]["pointing"]), 90.5),
    ("Fine-tuned leaf focus, new dataset (×)", round(sf["ft"]["focus_ratio"][0], 2), 0.68),
    ("Fine-tuned pointing, new dataset (%)", pp(sf["ft"]["pointing"]), 7.2),
    ("EfficientNet-B0 changed with grey background (%)", pp(sw["eff"]["flip_greybg"]), 63.5),
    ("ViT-B/16 leaf focus with random weights (×)", round(SAN["vit"]["focus_random"][0], 2), 1.44),
]
chk = pd.DataFrame(checks, columns=["Quantity", "This run", "Report"]).set_index("Quantity")
chk["Matches"] = np.where(np.isclose(chk["This run"].astype(float), chk["Report"].astype(float), atol=0.051), "yes", "no")
print(f"{(chk['Matches'] == 'yes').sum()} of {len(chk)} values match the report")
chk
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
for c in nb["cells"]:
    if c["cell_type"] == "code":
        c["source"] = c["source"].replace("__EPOCHS__", str(EPOCHS)).replace("__XAI_CAPS__", XAI_CAPS).replace("__SAN_N__", str(SAN_N))
nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                  "language_info": {"name": "python"}, "colab": {"name": "Rice_Leaf_Disease_Full_Pipeline.ipynb", "provenance": []}}
nbf.write(nb, out)
print("wrote", out, len(cells), "cells")
