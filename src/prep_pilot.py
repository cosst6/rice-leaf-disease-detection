"""Build the pilot manifest from the rice images reachable from GitHub."""
import csv, os, sys

G = sys.argv[1]
out = sys.argv[2]
rows = []

# 1. Dhan-Shomadhan (Bangladesh): thumbnails + label inventory from a public class-project repo
base = f"{G}/jena-mari_435GROUPWORK/Dhan-Shomadhan/preprocessing"
lab_map = {"brown_spot": "brown_spot", "rice_blast": "blast", "leaf_scald": "leaf_scald",
           "rice_tungro": "tungro", "sheath_blight": "sheath_blight"}
for r in csv.DictReader(open(f"{base}/inventory.csv")):
    p = f"{base}/thumbnails/{r['image_id']}.jpg"
    if os.path.exists(p):
        rows.append({"dataset": "DS_field" if r["background"] == "field" else "DS_white",
                     "path": p, "label": lab_map[r["disease"]]})

# 2. Thesis set on GitHub (aldrin233): originals only; originals + rotated copies as a leak demo
th = f"{G}/aldrin233_RiceDiseases-DataSet"
for folder, lab in [("Bacterial leaf blight", "bacterial_leaf_blight"), ("blast", "blast"), ("brownspot", "brown_spot")]:
    for sub in os.listdir(f"{th}/{folder}"):
        for f in sorted(os.listdir(f"{th}/{folder}/{sub}")):
            if f.lower().endswith((".jpg", ".jpeg", ".png")):
                p = f"{th}/{folder}/{sub}/{f}"
                if sub.lower() == "orig":
                    rows.append({"dataset": "TH", "path": p, "label": lab})
                rows.append({"dataset": "TH_aug", "path": p, "label": lab})

# 3. UCI rice leaf diseases (India), 120 images
u = f"{G}/PawarMukesh_RiceLeaf-Disease-Detector/bacterical disease"
for folder, lab in [("Bacterial leaf blight", "bacterial_leaf_blight"), ("Brown spot", "brown_spot"), ("Leaf smut", "leaf_smut")]:
    for f in sorted(os.listdir(f"{u}/{folder}")):
        if f.lower().endswith((".jpg", ".jpeg", ".png")):
            rows.append({"dataset": "UCI", "path": f"{u}/{folder}/{f}", "label": lab})

with open(out, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["dataset", "path", "label"])
    w.writeheader()
    w.writerows(rows)
import collections
print(collections.Counter((r["dataset"], r["label"]) for r in rows))
