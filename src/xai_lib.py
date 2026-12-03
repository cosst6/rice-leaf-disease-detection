"""Class-specific heatmaps for the explainability study.
CNNs : Grad-CAM (Selvaraju et al. 2017) on the last convolutional feature map.
ViT  : gradient-weighted attention rollout (Chefer, Gur & Wolf 2021, 'Transformer Interpretability
       Beyond Attention Visualization'; their simpler gradient x attention rule, no LRP).
Frozen models = ImageNet backbone + the logistic-regression head used in the experiments, rebuilt in torch
so the gradient flows from the rice classifier back into the image."""
import sys
sys.path.insert(0, "/home/claude/rice_study")
import numpy as np, torch, timm, cv2
from exp_lib import D, model, load_img, features, lr
from xai_splits import splits, CLASSES

torch.set_num_threads(2)
MEAN = torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
STD = torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)
VIT_MEAN = torch.tensor((0.5, 0.5, 0.5)).view(1, 3, 1, 1)


def to_tensor(im, bb):
    from PIL import Image
    a = np.asarray(im.resize((224, 224), Image.BICUBIC), dtype=np.float32) / 255.0
    x = torch.from_numpy(a).permute(2, 0, 1)[None]
    if bb.startswith("vit"):
        return (x - VIT_MEAN) / VIT_MEAN          # jx ViT weights use mean=std=0.5
    return (x - MEAN) / STD


class Frozen:
    """ImageNet backbone + sklearn LR head (StandardScaler + LogisticRegression) as one torch model."""

    def __init__(self, bb, setting, random_backbone=None):
        self.bb = bb
        tr, _ = splits()[setting]
        F = features(bb)
        clf = lr().fit(F[tr], D["lab"][tr])
        assert list(clf.classes_) == CLASSES
        sc, lg = clf.named_steps["standardscaler"], clf.named_steps["logisticregression"]
        self.mu = torch.tensor(sc.mean_, dtype=torch.float32)
        self.sd = torch.tensor(sc.scale_, dtype=torch.float32)
        self.W = torch.tensor(lg.coef_, dtype=torch.float32)
        self.b = torch.tensor(lg.intercept_, dtype=torch.float32)
        self.clf = clf
        if random_backbone is None:
            self.m = model(bb)
        else:                                       # sanity check: same head, randomised backbone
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
            return vit_rollout(self.m, lambda t: self.head(t), x, cls)
        A = self.m.forward_features(x)
        return gradcam(A, lambda a: self.head(a.mean((2, 3))), cls)


class FineTuned:
    def __init__(self, setting, random_backbone=None):
        self.bb = "efficientnet_b0"
        self.m = timm.create_model("efficientnet_b0", pretrained=False, num_classes=len(CLASSES))
        if random_backbone is None:
            self.m.load_state_dict(torch.load(f"/home/claude/rice_study/xai/ft_{setting}.pt", map_location="cpu"))
        else:
            sd = torch.load(f"/home/claude/rice_study/xai/ft_{setting}.pt", map_location="cpu")
            keep = {k: v for k, v in sd.items() if k.startswith("classifier")}
            torch.manual_seed(random_backbone)
            self.m.load_state_dict(keep, strict=False)
        self.m.eval()

    def explain(self, im, cls=None):
        A = self.m.forward_features(to_tensor(im, self.bb))
        return gradcam(A, lambda a: self.m.forward_head(a), cls)


def gradcam(A, head_fn, cls):
    A = A.detach().requires_grad_(True)
    logits = head_fn(A)
    p = int(logits.argmax(1)) if cls is None else cls
    logits[0, p].backward()
    w = A.grad.mean((2, 3), keepdim=True)
    cam = torch.relu((w * A).sum(1))[0].detach().numpy()
    return cam, p, torch.softmax(logits, 1)[0].detach().numpy()


def vit_rollout(m, head_fn, x, cls):
    attns = []
    hooks = [blk.attn.attn_drop.register_forward_hook(lambda mod, i, o: (o.retain_grad(), attns.append(o)))
             for blk in m.blocks]
    try:
        x = x.requires_grad_(True)
        f = m.forward_head(m.forward_features(x))       # CLS token, as in the cached features
        logits = head_fn(f)
        p = int(logits.argmax(1)) if cls is None else cls
        logits[0, p].backward()
    finally:
        for h in hooks:
            h.remove()
    T = attns[0].shape[-1]
    R = torch.eye(T)
    for a in attns:
        cam = (a.grad * a)[0].clamp(min=0).mean(0)       # heads averaged, positive gradient x attention
        R = R + cam @ R
    g = int(round((T - 1) ** 0.5))
    return R[0, 1:].reshape(g, g).detach().numpy(), p, torch.softmax(logits, 1)[0].detach().numpy()


# ---------------------------------------------------------------- measuring
def leaf_mask(im):
    hsv = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2HSV)
    m = ((hsv[..., 1] > 50) & (hsv[..., 2] > 40)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))


def to224(cam):
    h = cv2.resize(cam.astype(np.float32), (224, 224), interpolation=cv2.INTER_LINEAR)
    h = h - h.min()
    return h / (h.max() + 1e-12)


def mask224(im):
    return cv2.resize(leaf_mask(im), (224, 224), interpolation=cv2.INTER_NEAREST)


def leaf_stats(h, m):
    """share of heat on the leaf, leaf area, focus ratio (1 = no better than spreading heat evenly),
    pointing game (hottest pixel lands on the leaf, 5 px tolerance)."""
    share = float((h * m).sum() / (h.sum() + 1e-12))
    area = float(m.mean())
    md = cv2.dilate(m, np.ones((11, 11), np.uint8))
    y, x = np.unravel_index(np.argmax(h), h.shape)
    return {"share": share, "area": area, "ratio": share / max(area, 1e-6), "point": bool(md[y, x])}
