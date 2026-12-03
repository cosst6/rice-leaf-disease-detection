"""E6: full fine-tuning vs frozen features.  E7: light vs strong augmentation during fine-tuning.
Same clean splits: IN uses fold 0 of the grouped 5-fold split; W2F and F2W as in exp_lib."""
import sys, time
sys.path.insert(0, "/home/claude/rice_study")
from exp_lib import *
import torch, torch.nn as nn
from torchvision import transforms as T
from PIL import Image

torch.set_num_threads(2)
torch.manual_seed(0)
SIZE = 224
IMGS = [load_img(p) for p in D["paths"]]
lab = D["lab"]
classes_all = sorted(set(lab[np.isin(D["ds"], ["DS_white", "DS_field"])]))


def tfm(kind):
    norm = [T.ToTensor(), T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))]
    if kind == "test":
        return T.Compose([T.Resize((SIZE, SIZE))] + norm)
    if kind == "light":
        return T.Compose([T.Resize((SIZE, SIZE)), T.RandomHorizontalFlip(), T.RandomVerticalFlip()] + norm)
    if kind == "strong":
        return T.Compose([T.RandomResizedCrop(SIZE, scale=(0.4, 1.0), ratio=(0.5, 2.0)),
                          T.RandomHorizontalFlip(), T.RandomVerticalFlip(), T.RandomRotation(25),
                          T.ColorJitter(0.4, 0.4, 0.4, 0.05), T.RandomGrayscale(0.1),
                          T.RandomApply([T.GaussianBlur(5, (0.1, 2.0))], p=0.3)] + norm)


def train_eval(tr, te, kind, epochs=12):
    classes = sorted(set(lab[tr]))
    ci = {c: i for i, c in enumerate(classes)}
    m = model("efficientnet_b0")
    m.reset_classifier(len(classes))
    m.train()
    head = [p for n, p in m.named_parameters() if n.startswith("classifier")]
    body = [p for n, p in m.named_parameters() if not n.startswith("classifier")]
    opt = torch.optim.AdamW([{"params": body, "lr": 3e-4}, {"params": head, "lr": 2e-3}], weight_decay=1e-4)
    steps = epochs * int(np.ceil(len(tr) / 32))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[3e-4, 2e-3], total_steps=steps, pct_start=0.15)
    counts = collections.Counter(lab[tr])
    w = torch.tensor([len(tr) / (len(classes) * counts[c]) for c in classes], dtype=torch.float32)
    lossf = nn.CrossEntropyLoss(weight=w, label_smoothing=0.1)
    f = tfm(kind)
    t0 = time.time()
    for ep in range(epochs):
        order = np.random.RandomState(ep).permutation(tr)
        for b in range(0, len(order), 32):
            idx = order[b:b + 32]
            x = torch.stack([f(IMGS[i]) for i in idx])
            y = torch.tensor([ci[lab[i]] for i in idx])
            opt.zero_grad()
            loss = lossf(m(x), y)
            loss.backward()
            opt.step(); sched.step()
    m.eval()
    ft = tfm("test")
    preds = []
    with torch.no_grad():
        for b in range(0, len(te), 64):
            x = torch.stack([ft(IMGS[i]) for i in te[b:b + 64]])
            preds += [classes[k] for k in m(x).argmax(1).tolist()]
    return score(lab[te], np.array(preds)), time.time() - t0


tasks = {}
tr, te = next(folds(np.isin(D["ds"], ["DS_white", "DS_field"])))
tasks["IN_fold0"] = (tr, te)
for name in ["W2F", "F2W"]:
    s, t = bench_masks()[name]
    si, ti = np.where(s)[0], np.where(t)[0]
    tasks[name] = (si, ti[~np.isin(D["groups"][ti], D["groups"][si])])

out = {}
F = features("efficientnet_b0")
for name, (tr, te) in tasks.items():                 # frozen-feature reference on identical splits
    out[f"{name}_frozenLR"] = score(lab[te], lr().fit(F[tr], lab[tr]).predict(F[te]))
    print(name, "frozen LR", out[f"{name}_frozenLR"], flush=True)
for kind in ["light", "strong"]:
    for name, (tr, te) in tasks.items():
        r, sec = train_eval(tr, te, kind)
        out[f"{name}_ft_{kind}"] = r
        print(name, "fine-tune", kind, r, f"{sec/60:.1f} min", flush=True)
        save("E06_07_finetune", out)
