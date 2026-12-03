"""
rice_notsure.py  -  Does a rice-disease model know when it is wrong on a NEW dataset?

Pipeline (all steps CPU-friendly; GPU used if present):
  1. manifest : list images from several datasets with one canonical label set
  2. features : ImageNet-pretrained backbone features (frozen), cached to .npz
  3. run      : duplicate removal (perceptual hash, 8 orientations),
                in-domain score (clean grouped split vs leaky random split),
                train-on-A / test-on-B,
                "not sure" checks: softmax confidence (+ temperature scaling)
                and a learned "judge" model, error-detection AUROC,
                promised vs real error of "sure" answers, confidently-wrong rate,
                k labelled photos per class from the new dataset (k-shot fix).

Usage
  python rice_notsure.py manifest --data NAME=PATH [NAME=PATH ...] --out manifest.csv
        (PATH has one sub-folder per class; folder names are mapped to canonical labels)
  python rice_notsure.py features --manifest manifest.csv --backbone efficientnet_b0 \
        --weights efficientnet_b0_ra-3dd342df.pth --out feats_effb0.npz
  python rice_notsure.py run --manifest manifest.csv --features feats_effb0.npz --out results_effb0

Weights: timm ImageNet checkpoints (GitHub releases of rwightman/pytorch-image-models),
or leave --weights empty on Colab to let timm download them.
"""
import argparse, csv, json, os, re, sys, math, random, collections
import numpy as np

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

# ---------------------------------------------------------------- labels
CANON = [
    ("bacterial_leaf_blight", r"(bacterial.?leaf.?blight|^blb$|bacterial.?blight|bacterialblight|^blight$)"),
    ("bacterial_leaf_streak", r"(bacterial.?leaf.?streak|^bls$)"),
    ("bacterial_panicle_blight", r"(bacterial.?panicle)"),
    ("blast", r"(neck.?blast)"),           # kept separate below
    ("blast", r"(leaf.?blast|rice.?blast|^blast$|^blast[_ ])"),
    ("brown_spot", r"(narrow.?brown)"),    # kept separate below
    ("brown_spot", r"(brown.?spot|browon.?spot|brownspot)"),
    ("tungro", r"(tungro)"),
    ("leaf_scald", r"(leaf.?scald|scald)"),
    ("sheath_blight", r"(sheath.?blight)"),
    ("leaf_smut", r"(leaf.?smut|smut)"),
    ("hispa", r"(hispa)"),
    ("healthy", r"(healthy|normal)"),
    ("downy_mildew", r"(downy)"),
    ("dead_heart", r"(dead.?heart)"),
]


def canon_label(name):
    n = name.strip().lower().replace("-", "_")
    if re.search(r"neck.?blast", n):
        return "neck_blast"
    if re.search(r"narrow.?brown", n):
        return "narrow_brown_spot"
    for lab, pat in CANON:
        if re.search(pat, n):
            return lab
    return None


def list_images(root):
    out = []
    for folder, _, files in os.walk(root):
        for f in files:
            if os.path.splitext(f)[1].lower() in EXTS:
                out.append(os.path.join(folder, f))
    return sorted(out)


def cmd_manifest(a):
    rows = []
    for spec in a.data:
        name, root = spec.split("=", 1)
        n_skip = 0
        for p in list_images(root):
            rel = os.path.relpath(p, root).split(os.sep)
            if a.exclude and re.search(a.exclude, os.path.relpath(p, root), re.I):
                n_skip += 1
                continue
            lab = None
            for part in reversed(rel[:-1]):          # nearest folder that names a disease
                lab = canon_label(part)
                if lab:
                    break
            if lab is None:
                n_skip += 1
                continue
            rows.append({"dataset": name, "path": p, "label": lab})
        print(f"{name}: {sum(r['dataset'] == name for r in rows)} images, skipped {n_skip} (no label)")
    write_csv(a.out, rows, ["dataset", "path", "label"])
    print("labels:", collections.Counter((r["dataset"], r["label"]) for r in rows))


def write_csv(path, rows, fields):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def read_manifest(path):
    return list(csv.DictReader(open(path)))


# ---------------------------------------------------------------- images
def load_rgb(path, max_side=300):
    """Open, fix orientation, and shrink so the longer side is max_side.
    Shrinking every dataset to the same scale removes a resolution shortcut."""
    from PIL import Image, ImageOps
    im = Image.open(path)
    im = ImageOps.exif_transpose(im).convert("RGB")
    w, h = im.size
    s = max_side / max(w, h)
    if s < 1:
        im = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BILINEAR)
    return im


# ---------------------------------------------------------------- features
def cmd_features(a):
    import torch, timm
    rows = read_manifest(a.manifest)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if a.weights:
        m = timm.create_model(a.backbone, pretrained=False, num_classes=0)
        sd = torch.load(a.weights, map_location="cpu")
        sd = {k: v for k, v in sd.items() if not k.startswith(("classifier.", "fc.", "head."))}
        missing, unexpected = m.load_state_dict(sd, strict=False)
        assert not unexpected and all(k.startswith(("classifier", "fc", "head")) for k in missing), (missing, unexpected)
    else:
        m = timm.create_model(a.backbone, pretrained=True, num_classes=0)
    m.eval().to(dev)
    cfg = m.pretrained_cfg
    mean = torch.tensor(cfg.get("mean", (0.485, 0.456, 0.406))).view(1, 3, 1, 1)
    std = torch.tensor(cfg.get("std", (0.229, 0.224, 0.225))).view(1, 3, 1, 1)
    S = a.size
    feats = []
    batch = []

    def flush():
        x = torch.from_numpy(np.stack(batch)).permute(0, 3, 1, 2).float() / 255.0
        x = ((x - mean) / std).to(dev)
        with torch.no_grad():
            f = m(x)
        feats.append(f.cpu().numpy().astype(np.float32))
        batch.clear()

    for i, r in enumerate(rows):
        im = load_rgb(r["path"]).resize((S, S))
        batch.append(np.asarray(im, dtype=np.uint8))
        if len(batch) == a.batch:
            flush()
        if (i + 1) % 200 == 0:
            print(f"  {i + 1}/{len(rows)}", flush=True)
    if batch:
        flush()
    F = np.concatenate(feats)
    np.savez_compressed(a.out, feats=F, paths=np.array([r["path"] for r in rows]))
    print("saved", a.out, F.shape)


# ---------------------------------------------------------------- duplicates
def dhash_vecs(paths, S=17):
    """272-bit difference hash for 8 orientations of each image (+1/-1 vectors)."""
    from PIL import Image
    out = np.zeros((len(paths), 8, S * (S - 1)), dtype=np.int8)
    for i, p in enumerate(paths):
        g = np.asarray(load_rgb(p, 512).convert("L").resize((S, S), Image.BILINEAR), dtype=np.float32)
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
    A = H[:, 0, :].astype(np.float32)               # canonical orientation
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    thr = bits - 2 * max_frac * bits                  # similarity >= thr  <=> diff bits <= max_frac
    for o in range(8):
        Q = H[:, o, :].astype(np.float32)
        for s in range(0, n, 256):
            sim = Q[s:s + 256] @ A.T
            ii, jj = np.where(sim >= thr)
            for a_, b_ in zip(ii + s, jj):
                if a_ != b_:
                    ra, rb = find(a_), find(b_)
                    if ra != rb:
                        parent[ra] = rb
    roots = [find(i) for i in range(n)]
    remap = {r: k for k, r in enumerate(dict.fromkeys(roots))}
    return np.array([remap[r] for r in roots])


# ---------------------------------------------------------------- models
def fit_lr(X, y, C=1.0, seed=0):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000, class_weight="balanced", random_state=seed))
    clf.fit(X, y)
    return clf


def logits_of(clf, X):
    z = clf.decision_function(X)
    if z.ndim == 1:                                   # binary -> two logits
        z = np.stack([-z / 2, z / 2], 1)
    return z


def softmax(z, T=1.0):
    z = z / T
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def fit_temperature(z, y_idx):
    best, bestT = 1e18, 1.0
    for T in np.exp(np.linspace(np.log(0.05), np.log(20), 400)):
        p = softmax(z, T)
        nll = -np.mean(np.log(p[np.arange(len(y_idx)), y_idx] + 1e-12))
        if nll < best:
            best, bestT = nll, T
    return bestT


def ece(conf, correct, bins=15):
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return float(e)


def auroc(score, positive):
    """P(score of a positive > score of a negative); positive = correct prediction."""
    pos, neg = score[positive], score[~positive]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    ranks = np.empty(len(order))
    allv = np.concatenate([pos, neg])[order]
    # average ranks for ties
    i = 0
    r = np.arange(1, len(order) + 1, dtype=float)
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and allv[j + 1] == allv[i]:
            j += 1
        r[i:j + 1] = (i + j + 2) / 2.0
        i = j + 1
    ranks[order] = r
    rp = ranks[:len(pos)].sum()
    return float((rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def threshold_for_risk(conf, correct, risk=0.02):
    """Lowest confidence threshold whose accepted set has error <= risk (on calibration data)."""
    order = np.argsort(-conf)
    c, ok = conf[order], correct[order]
    err = np.cumsum(~ok) / np.arange(1, len(ok) + 1)
    good = np.where(err <= risk)[0]
    if len(good) == 0:
        return float(c[0]) + 1e-9                     # accept nothing
    return float(c[good.max()])


def judge_features(P, X_std, centroids):
    """Inputs for the 'second model' judge: confidence, margin, entropy, distance ratio (trust-score style)."""
    s = np.sort(P, 1)
    top, second = s[:, -1], s[:, -2]
    ent = -(P * np.log(P + 1e-12)).sum(1)
    pred = P.argmax(1)
    d = ((X_std[:, None, :] - centroids[None, :, :]) ** 2).sum(-1) ** 0.5
    d_pred = d[np.arange(len(pred)), pred]
    d_masked = d.copy()
    d_masked[np.arange(len(pred)), pred] = np.inf
    d_other = d_masked.min(1)
    trust = d_other / (d_pred + 1e-9)
    return np.stack([top, top - second, ent, np.log(trust + 1e-9), np.log(d_pred + 1e-9)], 1)


def selective_report(conf, correct, thr):
    acc_mask = conf >= thr
    cov = float(acc_mask.mean())
    err_acc = float((~correct[acc_mask]).mean()) if acc_mask.any() else float("nan")
    conf_wrong = float((acc_mask & ~correct).mean())
    return cov, err_acc, conf_wrong


def acc_at_coverage(conf, correct, cov=0.7):
    k = max(1, int(round(cov * len(conf))))
    idx = np.argsort(-conf)[:k]
    return float(correct[idx].mean())


# ---------------------------------------------------------------- experiment
def group_split(groups, labels, frac, rng):
    """Pick ~frac of groups per class (by majority label) for the held-out side."""
    g_lab = {}
    for g, l in zip(groups, labels):
        g_lab.setdefault(g, []).append(l)
    by_cls = collections.defaultdict(list)
    for g, ls in g_lab.items():
        by_cls[collections.Counter(ls).most_common(1)[0][0]].append(g)
    held = set()
    for c, gs in by_cls.items():
        gs = sorted(gs)
        rng.shuffle(gs)
        held.update(gs[:max(1, int(round(frac * len(gs))))])
    return np.array([g in held for g in groups])


def evaluate_transfer(Xs, ys, gs, Xt, yt, classes, rng, risk=0.02, seed=0):
    """Train on source (80% groups), calibrate on source (20%), test on target."""
    cal = group_split(gs, ys, 0.2, rng)
    clf = fit_lr(Xs[~cal], ys[~cal], seed=seed)
    cls = list(clf.classes_)
    assert cls == classes, (cls, classes)
    idx = {c: i for i, c in enumerate(cls)}
    zc, zt = logits_of(clf, Xs[cal]), logits_of(clf, Xt)
    yc_i = np.array([idx[c] for c in ys[cal]])
    yt_i = np.array([idx[c] for c in yt])
    T = fit_temperature(zc, yc_i)
    Pc, Pt = softmax(zc, T), softmax(zt, T)
    Pt_raw = softmax(zt, 1.0)
    ok_c = Pc.argmax(1) == yc_i
    ok_t = Pt.argmax(1) == yt_i
    conf_c, conf_t = Pc.max(1), Pt.max(1)
    thr = threshold_for_risk(conf_c, ok_c, risk)
    cov_c, err_c, _ = selective_report(conf_c, ok_c, thr)
    cov_t, err_t, cw_t = selective_report(conf_t, ok_t, thr)

    # learned judge: trained on source calibration predictions
    from sklearn.linear_model import LogisticRegression
    scaler = clf.named_steps["standardscaler"]
    Xc_std, Xt_std = scaler.transform(Xs[cal]), scaler.transform(Xt)
    Xtr_std = scaler.transform(Xs[~cal])
    ytr = ys[~cal]
    cents = np.stack([Xtr_std[ytr == c].mean(0) for c in cls])
    Jc, Jt = judge_features(Pc, Xc_std, cents), judge_features(Pt, Xt_std, cents)
    judge_auroc_t = float("nan")
    if ok_c.all() or (~ok_c).all():
        judge_note = "judge not trainable (calibration set has no errors or no correct cases)"
    else:
        j = LogisticRegression(max_iter=2000, class_weight="balanced").fit(Jc, ok_c)
        judge_auroc_t = auroc(j.predict_proba(Jt)[:, 1], ok_t)
        judge_note = ""
    from sklearn.metrics import f1_score
    return {
        "src_cal_acc": float(ok_c.mean()),
        "tgt_acc": float(ok_t.mean()),
        "tgt_macro_f1": float(f1_score(yt_i, Pt.argmax(1), average="macro")),
        "chance": 1.0 / len(cls),
        "T": float(T),
        "tgt_mean_conf_raw": float(Pt_raw.max(1).mean()),
        "tgt_mean_conf": float(conf_t.mean()),
        "tgt_ece_raw": ece(Pt_raw.max(1), Pt_raw.argmax(1) == yt_i),
        "tgt_ece": ece(conf_t, ok_t),
        "tgt_auroc_conf": auroc(conf_t, ok_t),
        "tgt_auroc_judge": judge_auroc_t,
        "judge_note": judge_note,
        "thr": thr,
        "src_cov_at_thr": cov_c, "src_err_sure": err_c,
        "tgt_cov_at_thr": cov_t, "tgt_err_sure": err_t, "tgt_conf_wrong": cw_t,
        "tgt_acc_at70": acc_at_coverage(conf_t, ok_t, 0.7),
        "n_src": int(len(ys)), "n_tgt": int(len(yt)),
    }


def kshot(Xs, ys, gs, Xt, yt, gt, classes, ks, reps, risk, seed=0):
    """Add k labelled target photos per class (whole duplicate groups held out from test)."""
    out = []
    for k in ks:
        for rep in range(reps):
            rng = random.Random(1000 * k + rep + seed)
            pick = np.zeros(len(yt), bool)
            for c in classes:
                gs_c = sorted({g for g, l in zip(gt, yt) if l == c})
                rng.shuffle(gs_c)
                chosen, n = [], 0
                for g in gs_c:
                    if n >= k:
                        break
                    chosen.append(g)
                    n += int(((gt == g) & (yt == c)).sum())
                pick |= np.isin(gt, chosen) & (yt == c)
            # every class must keep some test images
            test = ~np.isin(gt, np.unique(gt[pick]))
            if any((yt[test] == c).sum() == 0 for c in classes):
                continue
            Xa = np.concatenate([Xs, Xt[pick]])
            ya = np.concatenate([ys, yt[pick]])
            ga = np.concatenate([gs, gt[pick] + 10_000_000])
            r = evaluate_transfer(Xa, ya, ga, Xt[test], yt[test], classes, random.Random(rep), risk, seed=rep)
            r.update({"k": k, "rep": rep, "n_shots_used": int(pick.sum())})
            out.append(r)
    return out


def cmd_run(a):
    rows = read_manifest(a.manifest)
    D = np.load(a.features, allow_pickle=False)
    F, fpaths = D["feats"], list(D["paths"])
    assert fpaths == [r["path"] for r in rows], "features do not match manifest order"
    os.makedirs(a.out, exist_ok=True)
    ds = np.array([r["dataset"] for r in rows])
    lab = np.array([r["label"] for r in rows])
    paths = [r["path"] for r in rows]

    # 1. duplicates (cached)
    gcache = os.path.join(a.out, "groups.npy")
    if os.path.exists(gcache):
        groups = np.load(gcache)
    else:
        print("hashing for duplicates ...", flush=True)
        groups = duplicate_groups(paths, a.max_frac)
        np.save(gcache, groups)
    dup = {}
    for d in sorted(set(ds)):
        m = ds == d
        n, ng = int(m.sum()), len(set(groups[m]))
        mixed = sum(1 for g in set(groups[m]) if len(set(lab[(groups == g) & m])) > 1)
        dup[d] = {"images": n, "distinct_photos": ng, "dup_share": round(1 - ng / n, 4), "label_conflict_groups": mixed}
    cross = collections.Counter()
    for g in set(groups):
        dd = sorted(set(ds[groups == g]))
        if len(dd) > 1:
            cross[" & ".join(dd)] += 1
    print("duplicates:", json.dumps(dup, indent=1), "\ncross-dataset duplicate groups:", dict(cross))

    # drop label-conflicting groups everywhere
    bad = {g for g in set(groups) if len(set(lab[groups == g])) > 1}
    keep = ~np.isin(groups, list(bad))

    results = {"duplicates": dup, "cross_dataset_dup_groups": dict(cross), "dropped_conflict_groups": len(bad),
               "in_domain": {}, "transfer": [], "kshot": []}

    # 2. in-domain: clean grouped split vs leaky random split (mean of 5 repeats)
    from sklearn.metrics import accuracy_score
    for d in sorted(set(ds)):
        m = (ds == d) & keep
        X, y, g = F[m], lab[m], groups[m]
        if len(set(y)) < 2:
            continue
        accs_clean, accs_leaky = [], []
        for rep in range(5):
            rng = random.Random(rep)
            te = group_split(g, y, 0.2, rng)
            clf = fit_lr(X[~te], y[~te], seed=rep)
            accs_clean.append(accuracy_score(y[te], clf.predict(X[te])))
            rs = np.random.RandomState(rep)
            te2 = rs.rand(len(y)) < 0.2
            clf2 = fit_lr(X[~te2], y[~te2], seed=rep)
            accs_leaky.append(accuracy_score(y[te2], clf2.predict(X[te2])))
        results["in_domain"][d] = {"classes": sorted(set(y)), "n": int(m.sum()),
                                   "acc_clean_grouped": float(np.mean(accs_clean)),
                                   "acc_random_split": float(np.mean(accs_leaky))}
    print("in-domain:", json.dumps(results["in_domain"], indent=1))

    # 3. transfer for every ordered pair sharing >= 2 classes (+ any extra pairs given)
    names = sorted(d for d in set(ds) if not d.endswith("_aug"))   # *_aug sets: in-domain leak demo only
    pairs =[(s, t) for s in names for t in names if s != t]
    for s, t in pairs:
        shared = sorted(set(lab[(ds == s) & keep]) & set(lab[(ds == t) & keep]))
        if len(shared) < 2:
            continue
        ms = (ds == s) & keep & np.isin(lab, shared)
        mt = (ds == t) & keep & np.isin(lab, shared)
        # remove target photos that also appear (near-duplicate) in the source
        src_groups = set(groups[ms])
        leak = mt & np.isin(groups, list(src_groups))
        mt = mt & ~leak
        if a.max_src and ms.sum() > a.max_src:          # cap source size (whole groups) to keep runs fast
            rs = random.Random(7)
            gl = sorted(set(groups[ms]))
            rs.shuffle(gl)
            keep_g, n = [], 0
            for g in gl:
                if n >= a.max_src:
                    break
                keep_g.append(g)
                n += int((ms & (groups == g)).sum())
            ms = ms & np.isin(groups, keep_g)
        reps = []
        for rep in range(a.reps):
            r = evaluate_transfer(F[ms], lab[ms], groups[ms], F[mt], lab[mt], shared, random.Random(rep), a.risk, seed=rep)
            reps.append(r)
        agg = {k: float(np.nanmean([r[k] for r in reps])) for k in reps[0] if isinstance(reps[0][k], (int, float))}
        agg.update({"source": s, "target": t, "classes": shared, "target_dups_removed": int(leak.sum()),
                    "judge_note": reps[0]["judge_note"]})
        results["transfer"].append(agg)
        print(f"{s} -> {t} {shared}: acc {agg['tgt_acc']:.3f} (chance {agg['chance']:.2f}), "
              f"AUROC conf {agg['tgt_auroc_conf']:.3f} judge {agg['tgt_auroc_judge']:.3f}, "
              f"promised err {agg['src_err_sure']:.3f} real err {agg['tgt_err_sure']:.3f} at cov {agg['tgt_cov_at_thr']:.2f}", flush=True)
        if a.ks:
            ks_res = kshot(F[ms], lab[ms], groups[ms], F[mt], lab[mt], groups[mt], shared,
                           [int(k) for k in a.ks.split(",")], a.kreps, a.risk)
            for r in ks_res:
                r.update({"source": s, "target": t})
            results["kshot"] += ks_res

    with open(os.path.join(a.out, "results.json"), "w") as fh:
        json.dump(results, fh, indent=1)
    print("saved", os.path.join(a.out, "results.json"))


def main():
    p = argparse.ArgumentParser()
    sp = p.add_subparsers(dest="cmd", required=True)
    m = sp.add_parser("manifest")
    m.add_argument("--data", nargs="+", required=True)
    m.add_argument("--out", default="manifest.csv")
    m.add_argument("--exclude", default="augment", help="regex; matching relative paths are skipped (default drops augmented copies)")
    f = sp.add_parser("features")
    f.add_argument("--manifest", required=True)
    f.add_argument("--backbone", default="efficientnet_b0")
    f.add_argument("--weights", default="")
    f.add_argument("--size", type=int, default=224)
    f.add_argument("--batch", type=int, default=32)
    f.add_argument("--out", required=True)
    r = sp.add_parser("run")
    r.add_argument("--manifest", required=True)
    r.add_argument("--features", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--max-frac", type=float, default=0.10)
    r.add_argument("--risk", type=float, default=0.02, help="error allowed among 'sure' answers on source data")
    r.add_argument("--reps", type=int, default=5)
    r.add_argument("--ks", default="1,3,5,10,20")
    r.add_argument("--kreps", type=int, default=5)
    r.add_argument("--max-src", type=int, default=4000, help="max source images per transfer run (0 = all)")
    a = p.parse_args()
    {"manifest": cmd_manifest, "features": cmd_features, "run": cmd_run}[a.cmd](a)


if __name__ == "__main__":
    main()
