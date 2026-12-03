"""E8: fight the background shortcut.
 (a) grey-world colour constancy on every image (removes lighting/camera colour cast)
 (b) background swap for white->field: cut the leaf out of each white-background photo
     (low-saturation grey = background) and paste it on crops of unlabelled field photos;
     train on originals + 3 swapped copies each. Field labels are never used.
"""
import sys
sys.path.insert(0, "/home/claude/rice_study")
from exp_lib import *
import cv2
from PIL import Image

bb = sys.argv[1] if len(sys.argv) > 1 else "efficientnet_b0"
out = {"backbone": bb}


def grey_world(im):
    a = np.asarray(im, dtype=np.float32)
    m = a.reshape(-1, 3).mean(0)
    a = a * (m.mean() / (m + 1e-6))
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


Fg = features(bb, transform=grey_world, tag="_greyworld")
r = evaluate(Fg); show("E8a grey-world colour constancy", r); out["grey_world"] = r

# ---- (b) background swap
def leaf_mask(im):
    hsv = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2HSV)
    m = ((hsv[..., 1] > 50) & (hsv[..., 2] > 40)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    return m


import torch
torch.set_num_threads(2)
m = model(bb)
cfg = m.pretrained_cfg
mean = torch.tensor(cfg.get("mean", (0.485, 0.456, 0.406))).view(1, 3, 1, 1)
std = torch.tensor(cfg.get("std", (0.229, 0.224, 0.225))).view(1, 3, 1, 1)


def embed(ims):
    outs = []
    for b in range(0, len(ims), 32):
        x = torch.from_numpy(np.stack([np.asarray(preprocess(i, 224, "squash")) for i in ims[b:b + 32]])).permute(0, 3, 1, 2).float() / 255
        with torch.no_grad():
            outs.append(m((x - mean) / std).numpy())
    return np.concatenate(outs)


ds, lab = D["ds"], D["lab"]
white = np.where(ds == "DS_white")[0]
field = np.where(ds == "DS_field")[0]
field_ims = [load_img(D["paths"][i]) for i in field]
rng = np.random.RandomState(0)
cov = []
aug_ims, aug_lab = [], []
for i in white:
    im = load_img(D["paths"][i])
    mk = leaf_mask(im)
    cov.append(mk.mean())
    for k in range(3):
        bg = field_ims[rng.randint(len(field_ims))]
        W_, H_ = im.size
        s = max(W_ / bg.size[0], H_ / bg.size[1]) * rng.uniform(1.0, 1.6)
        bgr = bg.resize((int(bg.size[0] * s) + 1, int(bg.size[1] * s) + 1))
        x0, y0 = rng.randint(0, bgr.size[0] - W_ + 1), rng.randint(0, bgr.size[1] - H_ + 1)
        bgc = np.asarray(bgr.crop((x0, y0, x0 + W_, y0 + H_)))
        comp = np.where(mk[..., None] > 0, np.asarray(im), bgc)
        aug_ims.append(Image.fromarray(comp.astype(np.uint8))); aug_lab.append(lab[i])
print(f"leaf mask covers {100*np.mean(cov):.1f}% of white photos on average", flush=True)
Image.fromarray(np.concatenate([np.asarray(aug_ims[j].resize((100, 220))) for j in range(0, 18, 3)], 1)).save(
    "/tmp/claude-0/-home-claude/9c495f36-d69f-549b-93ce-66c312336918/scratchpad/swap.png")
Faug = embed(aug_ims)
F = features(bb)
ti = field[~np.isin(D["groups"][field], D["groups"][white])]
base = lr(0.1).fit(F[white], lab[white]).predict(F[ti])
both = lr(0.1).fit(np.concatenate([F[white], Faug]), np.concatenate([lab[white], aug_lab])).predict(F[ti])
only = lr(0.1).fit(Faug, np.array(aug_lab)).predict(F[ti])
out["W2F_plain_C0.1"] = score(lab[ti], base)
out["W2F_bg_swap_plus_originals"] = score(lab[ti], both)
out["W2F_bg_swap_only"] = score(lab[ti], only)
out["leaf_mask_mean_cover"] = float(np.mean(cov))
for k in ["W2F_plain_C0.1", "W2F_bg_swap_plus_originals", "W2F_bg_swap_only"]:
    print("E8b", k, out[k], flush=True)
save("E08_background", out)
