#!/usr/bin/env python3
"""
rice_dataset_tools.py  -  two small tools for the 11,790-image rice leaf dataset.

Needs: pip install pillow numpy

1) FIND THE SOURCE  - which original dataset(s) were the images copied from?
   python rice_dataset_tools.py source --big BIG_DIR --sources SRC_DIR1 SRC_DIR2 ...

2) CLEAN SPLIT      - find near-copies inside the big set, measure the leak,
                      and make a train/val/test split that keeps copies together.
   python rice_dataset_tools.py split --big BIG_DIR --out OUT_DIR [--copy]

BIG_DIR is the folder of the 11,790 images (one sub-folder per class).
SRC_DIR is a folder of ORIGINAL images you downloaded (Mendeley datasets etc.).

How it works (simple): every image is shrunk to 17x17 grey pixels and turned into
a 272-bit "fingerprint" (is each pixel brighter than its left neighbour?).
Two copies of the same photo have almost the same fingerprint. We also compare
all 8 flips/rotations (90 degree steps), so flipped or rotated copies are found.

Limits: it finds flips, 90-degree rotations, brightness/colour changes, resizing,
re-saving. It can MISS small-angle rotations (e.g. 15 degrees) and heavy zoom/crops,
so the numbers are a MINIMUM. Look at the distance histogram and adjust --max-frac.
"""
import argparse
import csv
import os
import random
import shutil
from collections import Counter, defaultdict

import numpy as np
from PIL import Image

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
S = 17                      # images are shrunk to S x S grey pixels
NBITS = S * (S - 1)         # 272 bits per fingerprint


# ----------------------------------------------------------------- helpers
def list_images(root):
    found = []
    for folder, _, files in os.walk(root):
        for f in files:
            if os.path.splitext(f)[1].lower() in EXTS:
                found.append(os.path.join(folder, f))
    return sorted(found)


def small_gray(path):
    """Open an image and shrink it to S x S grey pixels. Returns None if unreadable."""
    try:
        with Image.open(path) as im:
            im.draft("L", (128, 128))            # faster for big JPEGs
            im = im.convert("L").resize((S, S), Image.LANCZOS)
            return np.asarray(im, dtype=np.float32)
    except Exception:
        return None


def orientations(a):
    """The 8 ways to rotate / flip a square array (first one is the original)."""
    out = []
    for k in range(4):
        r = np.rot90(a, k)
        out.append(r)
        out.append(np.fliplr(r))
    return out


def to_vec(a):
    """272 bits (as -1/+1): is each pixel brighter than its left neighbour?"""
    bits = a[:, 1:] > a[:, :-1]
    return bits.astype(np.float32).ravel() * 2 - 1


def hash_images(paths, all8, label):
    """Returns (list of readable paths, array of fingerprints)."""
    vecs, ok, bad = [], [], 0
    for i, p in enumerate(paths, 1):
        a = small_gray(p)
        if a is None:
            bad += 1
            continue
        vecs.append(np.stack([to_vec(o) for o in orientations(a)]) if all8 else to_vec(a))
        ok.append(p)
        if i % 2000 == 0:
            print(f"  {label}: {i}/{len(paths)}")
    if bad:
        print(f"  {label}: skipped {bad} unreadable files")
    return ok, np.array(vecs, dtype=np.float32)


def best_matches(Q8, A, chunk=200):
    """
    For each image in Q8 (shape N x 8 x n, all orientations) find the closest
    fingerprint in A (shape M x n). Returns (distance as a fraction of bits, index in A).
    """
    N, _, n = Q8.shape
    AT = np.ascontiguousarray(A.T)
    frac = np.empty(N, np.float32)
    idx = np.empty(N, np.int64)
    for i in range(0, N, chunk):
        q = Q8[i:i + chunk]
        sim = (q.reshape(-1, n) @ AT).reshape(len(q), 8, -1).max(axis=1)
        j = sim.argmax(axis=1)
        s = sim[np.arange(len(j)), j]
        frac[i:i + chunk] = (n - s) / (2 * n)     # sim = n - 2*differences
        idx[i:i + chunk] = j
    return frac, idx


def class_of(path):
    return os.path.basename(os.path.dirname(path))


# ----------------------------------------------------------------- tool 1
def cmd_source(args):
    big_paths = list_images(args.big)
    print(f"Big set: {len(big_paths)} images")
    big_ok, Q8 = hash_images(big_paths, True, "big set")

    results = {}                                   # source name -> (frac, idx, paths)
    for src in args.sources:
        name = os.path.basename(os.path.normpath(src))
        sp = list_images(src)
        print(f"Source '{name}': {len(sp)} images")
        s_ok, A = hash_images(sp, False, name)
        if len(s_ok) == 0:
            print("  (no readable images, skipped)")
            continue
        frac, idx = best_matches(Q8, A)
        results[name] = (frac, idx, s_ok)

    if not results:
        print("No sources could be read.")
        return

    names = list(results)
    all_frac = np.stack([results[n][0] for n in names])        # (sources, N)
    best_src = all_frac.argmin(axis=0)
    best_frac = all_frac.min(axis=0)
    matched = best_frac <= args.max_frac
    N = len(big_ok)

    print("\n=== RESULT ===")
    print(f"Threshold: fingerprints differ in at most {args.max_frac:.0%} of bits")
    for n in names:
        c = int((results[n][0] <= args.max_frac).sum())
        print(f"  {n:35s} matches {c:6d} of {N}  ({c / N:.1%})")
    print(f"  Matched to at least one source : {int(matched.sum())} ({matched.mean():.1%})")
    print(f"  Matched to NO source           : {int((~matched).sum())} ({(~matched).mean():.1%})")

    print("\nBy class (matched / total, best source):")
    per_class = defaultdict(lambda: [0, 0, Counter()])
    for i, p in enumerate(big_ok):
        c = class_of(p)
        per_class[c][1] += 1
        if matched[i]:
            per_class[c][0] += 1
            per_class[c][2][names[best_src[i]]] += 1
    for c, (m, t, cnt) in sorted(per_class.items()):
        top = cnt.most_common(1)[0][0] if cnt else "-"
        print(f"  {c:30s} {m:5d} / {t:5d}   {top}")

    print("\nDistance histogram (best match for each big-set image):")
    edges = np.arange(0, 0.52, 0.02)
    counts, _ = np.histogram(best_frac, bins=edges)
    for lo, c in zip(edges[:-1], counts):
        print(f"  {lo:4.2f}-{lo + 0.02:4.2f} {'#' * int(60 * c / max(counts.max(), 1)):60s} {c}")
    print("  Matches should pile up on the LEFT, non-matches on the right.")
    print("  If you see two separate humps, pick --max-frac in the gap between them.")

    out_csv = os.path.join(os.getcwd(), "source_matches.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["big_image", "class", "best_source", "best_source_image", "distance_frac", "matched"])
        for i, p in enumerate(big_ok):
            nm = names[best_src[i]]
            frac, idx, s_ok = results[nm]
            w.writerow([p, class_of(p), nm, s_ok[idx[i]], f"{best_frac[i]:.4f}", bool(matched[i])])
    print(f"\nFull list saved to {out_csv}")


# ----------------------------------------------------------------- tool 2
def find_root(parent, x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


def cmd_split(args):
    paths = list_images(args.big)
    print(f"Big set: {len(paths)} images")
    ok, Q8 = hash_images(paths, True, "big set")
    N, _, n = Q8.shape
    classes = [class_of(p) for p in ok]
    A_T = np.ascontiguousarray(Q8[:, 0, :].T)       # orientation 0 = the image as it is
    thr = n - 2 * n * args.max_frac                  # similarity needed to call two images copies

    parent = list(range(N))
    chunk = 200
    for i0 in range(0, N, chunk):
        q = Q8[i0:i0 + chunk]
        m = len(q)
        sim = (q.reshape(-1, n) @ A_T).reshape(m, 8, N).max(axis=1)
        sim[np.arange(m), i0 + np.arange(m)] = -1e9        # ignore "match with itself"
        for a, b in np.argwhere(sim >= thr):
            ra, rb = find_root(parent, i0 + int(a)), find_root(parent, int(b))
            if ra != rb:
                parent[ra] = rb
        if (i0 // chunk) % 10 == 0:
            print(f"  comparing: {min(i0 + chunk, N)}/{N}")

    clusters = defaultdict(list)
    for i in range(N):
        clusters[find_root(parent, i)].append(i)
    cl_of = {i: r for r, mem in clusters.items() for i in mem}
    sizes = np.array([len(m) for m in clusters.values()])

    print("\n=== NEAR-COPY REPORT ===")
    print(f"Images: {N}")
    print(f"Distinct photos (groups of copies): {len(clusters)}   (about {N / len(clusters):.1f} images per photo)")
    print(f"Images that have at least one near-copy: {int((sizes[sizes > 1]).sum())} ({(sizes[sizes > 1]).sum() / N:.1%})")
    print(f"Largest group: {sizes.max()} images")
    if sizes.max() > 50:
        print("  WARNING: a very large group usually means --max-frac is too loose. Lower it and re-run.")
    mixed = sum(1 for mem in clusters.values() if len({classes[i] for i in mem}) > 1)
    print(f"Groups that mix different class folders: {mixed}  (possible wrong labels or too-loose threshold)")

    # --- how bad is a normal random split?
    rng = random.Random(args.seed)
    order = list(range(N))
    rng.shuffle(order)
    n_test, n_val = N // 10, N // 10
    test, train = order[:n_test], order[n_test + n_val:]
    train_groups = {cl_of[i] for i in train}
    leaked = sum(1 for i in test if cl_of[i] in train_groups)
    print("\n=== LEAK CHECK (normal random 80/10/10 split) ===")
    print(f"Test images that have a near-copy in TRAIN: {leaked} of {len(test)}  ({leaked / max(len(test), 1):.1%})")
    print("  This share of your test score is measured on photos the model has effectively seen.")
    print("  (Minimum estimate: copies with small-angle rotation or zoom are not detected.)")

    # --- clean split: keep every group of copies together, per class
    by_class = defaultdict(list)
    for r, mem in clusters.items():
        top = Counter(classes[i] for i in mem).most_common(1)[0][0]
        by_class[top].append(r)
    split_of = {}
    for cls, roots in by_class.items():
        rng.shuffle(roots)
        total = sum(len(clusters[r]) for r in roots)
        got_test = got_val = 0
        for r in roots:
            size = len(clusters[r])
            if got_test < 0.10 * total:
                split_of[r] = "test"
                got_test += size
            elif got_val < 0.10 * total:
                split_of[r] = "val"
                got_val += size
            else:
                split_of[r] = "train"

    os.makedirs(args.out, exist_ok=True)
    csv_path = os.path.join(args.out, "split.csv")
    counts = Counter()
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "class", "group", "split"])
        for i, p in enumerate(ok):
            sp = split_of[cl_of[i]]
            counts[sp] += 1
            w.writerow([p, classes[i], cl_of[i], sp])
            if args.copy:
                dst_dir = os.path.join(args.out, sp, classes[i])
                os.makedirs(dst_dir, exist_ok=True)
                shutil.copy2(p, os.path.join(dst_dir, f"{i}_{os.path.basename(p)}"))
    print("\n=== CLEAN SPLIT ===")
    print(f"train {counts['train']}   val {counts['val']}   test {counts['test']}")
    print(f"List saved to {csv_path}" + ("  (images copied too)" if args.copy else "  (use --copy to copy the images)"))
    print("Now train ONLY on 'train'. Augment ONLY the train images. Score ONCE on 'test'.")


# ----------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    s1 = sub.add_parser("source", help="find which original datasets the big set was copied from")
    s1.add_argument("--big", required=True)
    s1.add_argument("--sources", nargs="+", required=True)
    s1.add_argument("--max-frac", type=float, default=0.10, help="max share of differing bits to call it a match (default 0.10)")
    s1.set_defaults(fn=cmd_source)

    s2 = sub.add_parser("split", help="find near-copies, measure the leak, make a clean split")
    s2.add_argument("--big", required=True)
    s2.add_argument("--out", required=True)
    s2.add_argument("--copy", action="store_true", help="also copy images into train/val/test folders")
    s2.add_argument("--max-frac", type=float, default=0.10)
    s2.add_argument("--seed", type=int, default=42)
    s2.set_defaults(fn=cmd_split)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
