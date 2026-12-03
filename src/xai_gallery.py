"""Build heatmap tiles for the report: original photo + one overlay per model, leaf outlined where measurable."""
import sys, json
sys.path.insert(0, "/home/claude/rice_study")
import numpy as np, cv2
from PIL import Image
from xai_lib import *

OUT = "/home/claude/rice_study/xai/tiles"
R = json.load(open("/home/claude/rice_study/xai/xai_results.json"))
H = {s: np.load(f"/home/claude/rice_study/xai/heat_{s}.npz") for s in ["white", "field"]}
KEYS = ["eff", "r50", "vit", "ft"]
S = 200


def overlay(im, h, mask=None):
    base = np.asarray(im.resize((S, S), Image.BICUBIC)).astype(np.float32)
    hc = cv2.resize(h.astype(np.float32), (S, S))
    col = cv2.applyColorMap((hc * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)[..., ::-1].astype(np.float32)
    a = (0.25 + 0.6 * hc)[..., None]
    out = base * (1 - a) + col * a
    if mask is not None:
        cs, _ = cv2.findContours(cv2.resize(mask, (S, S), interpolation=cv2.INTER_NEAREST), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        out = np.ascontiguousarray(out.astype(np.uint8))
        cv2.drawContours(out, cs, -1, (120, 230, 255), 1)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


rows_out = []


def pick(setting, want):
    rows = R[setting]["rows"]
    chosen = []
    for cls, rule in want:
        c = [r for r in rows if CLASSES[r["y"]] == cls and rule(r)]
        if c:
            chosen.append(max(c, key=lambda r: r["vit"]["ratio"]))
    return chosen


white_rows = pick("white", [("brown_spot", lambda r: sum(r[k]["pred"] == r["y"] for k in KEYS) >= 3),
                            ("blast", lambda r: sum(r[k]["pred"] == r["y"] for k in KEYS) >= 3),
                            ("leaf_scald", lambda r: sum(r[k]["pred"] == r["y"] for k in KEYS) >= 3)])
field_rows = pick("field", [("sheath_blight", lambda r: r["ft"]["pred"] != r["y"] and r["ft"]["ratio"] < 0.7),
                            ("tungro", lambda r: r["ft"]["pred"] != r["y"] and r["ft"]["ratio"] < 0.7)])

for setting, rows in [("white", white_rows), ("field", field_rows)]:
    for r in rows:
        i = r["idx"]; im = load_img(D["paths"][i]); mk = leaf_mask(im)
        name = f"{setting}_{i}"
        im.resize((S, S), Image.BICUBIC).save(f"{OUT}/{name}_photo.jpg", quality=88)
        cells = []
        for k in KEYS:
            overlay(im, H[setting][f"{k}_{i}"], mk).save(f"{OUT}/{name}_{k}.jpg", quality=88)
            cells.append({"model": k, "pred": CLASSES[r[k]["pred"]], "ok": r[k]["pred"] == r["y"], "ratio": r[k]["ratio"]})
        rows_out.append({"setting": setting, "name": name, "true": CLASSES[r["y"]], "cells": cells})

# field photos explained by white-trained models (no leaf outline possible)
models = {"eff": Frozen("efficientnet_b0", "white"), "r50": Frozen("resnet50", "white"),
          "vit": Frozen("vit_base_patch16_224", "white"), "ft": FineTuned("white")}
fidx = np.where(D["ds"] == "DS_field")[0]
for cls in ["brown_spot", "blast"]:
    i = [j for j in fidx if D["lab"][j] == cls][7]
    im = load_img(D["paths"][i]); name = f"fieldphoto_{i}"
    im.resize((S, S), Image.BICUBIC).save(f"{OUT}/{name}_photo.jpg", quality=88)
    cells = []
    for k, M in models.items():
        cam, p, _ = M.explain(im)
        overlay(im, to224(cam)).save(f"{OUT}/{name}_{k}.jpg", quality=88)
        cells.append({"model": k, "pred": CLASSES[p], "ok": CLASSES[p] == cls, "ratio": None})
    rows_out.append({"setting": "fieldphoto", "name": name, "true": cls, "cells": cells})
json.dump(rows_out, open("/home/claude/rice_study/xai/gallery.json", "w"), indent=1)
print(len(rows_out), "rows")
