"""Fine-tune EfficientNet-B0 (same recipe as experiment 6, light flips, 12 epochs) and save the weights."""
import sys, time, json
sys.path.insert(0, "/home/claude/rice_study")
import numpy as np, torch, torch.nn as nn, collections
from torchvision import transforms as T
from exp_lib import D, model, load_img, score
from xai_splits import splits, CLASSES

torch.set_num_threads(2)
setting = sys.argv[1]
tr, te = splits()[setting]
torch.manual_seed(0)
lab = D["lab"]
ci = {c: i for i, c in enumerate(CLASSES)}
norm = [T.ToTensor(), T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))]
f_tr = T.Compose([T.Resize((224, 224)), T.RandomHorizontalFlip(), T.RandomVerticalFlip()] + norm)
f_te = T.Compose([T.Resize((224, 224))] + norm)
imgs = {i: load_img(D["paths"][i]) for i in np.concatenate([tr, te])}
m = model("efficientnet_b0"); m.reset_classifier(len(CLASSES)); m.train()
head = [p for n, p in m.named_parameters() if n.startswith("classifier")]
body = [p for n, p in m.named_parameters() if not n.startswith("classifier")]
opt = torch.optim.AdamW([{"params": body, "lr": 3e-4}, {"params": head, "lr": 2e-3}], weight_decay=1e-4)
E = 12
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[3e-4, 2e-3], total_steps=E * int(np.ceil(len(tr) / 32)), pct_start=0.15)
cnt = collections.Counter(lab[tr])
w = torch.tensor([len(tr) / (len(CLASSES) * cnt[c]) for c in CLASSES], dtype=torch.float32)
lossf = nn.CrossEntropyLoss(weight=w, label_smoothing=0.1)
t0 = time.time()
for ep in range(E):
    order = np.random.RandomState(ep).permutation(tr)
    for b in range(0, len(order), 32):
        idx = order[b:b + 32]
        x = torch.stack([f_tr(imgs[i]) for i in idx]); y = torch.tensor([ci[lab[i]] for i in idx])
        opt.zero_grad(); lossf(m(x), y).backward(); opt.step(); sched.step()
m.eval()
with torch.no_grad():
    pred = np.concatenate([m(torch.stack([f_te(imgs[i]) for i in te[b:b + 64]])).argmax(1).numpy() for b in range(0, len(te), 64)])
r = score(lab[te], np.array(CLASSES)[pred])
torch.save(m.state_dict(), f"/home/claude/rice_study/xai/ft_{setting}.pt")
json.dump({**r, "minutes": (time.time() - t0) / 60}, open(f"/home/claude/rice_study/xai/ft_{setting}.json", "w"))
print(setting, r, f"{(time.time()-t0)/60:.1f} min", flush=True)
