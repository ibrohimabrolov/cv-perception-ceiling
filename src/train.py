"""Train and evaluate one model (imitation of shortest-path actions from egocentric views).

Models
  cnn    : RGB frames (last k frames stacked as 3k channels) -> 3 conv blocks (32/64/64, 3x3, ReLU, max-pool) -> FC 128 -> 3
  linear : RGB frames -> flatten -> linear -> 3            (logistic-regression baseline)
  symcnn : symbolic view one-hot (object 11 + colour 6 + state 3 = 20 channels per frame) -> 2 conv (64) -> FC 128 -> 3
Loss: cross-entropy against a uniform target over the optimal-action set; a prediction is correct if it is in the set.
Model selection: best validation accuracy over epochs (early stopping, patience 2). Test sets are used once, at the end.
"""
import argparse, json, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from models import CNN, SymCNN

p = argparse.ArgumentParser()
p.add_argument("--train", nargs="+", required=True)
p.add_argument("--val", nargs="+", required=True)
p.add_argument("--test", nargs="+", required=True, help="name=path pairs")
p.add_argument("--model", default="cnn", choices=["cnn", "linear", "symcnn"])
p.add_argument("--k", type=int, default=1, help="number of frames (history length)")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--n_layouts", type=int, default=0, help="use only the first N training layouts (0 = all)")
p.add_argument("--epochs", type=int, default=10)
p.add_argument("--down", type=int, default=2, help="average-pool RGB frames by this factor (2: 56x56 -> 28x28, 8-px tiles become 4-px tiles)")
p.add_argument("--patience", type=int, default=2)
p.add_argument("--out", required=True)
a = p.parse_args()
torch.manual_seed(a.seed); np.random.seed(a.seed)
torch.set_num_threads(int(os.environ.get("THREADS", "2")))


def load(paths, n_layouts=0):
    parts, off = [], 0
    for path in paths:
        d = np.load(path)
        keep = np.ones(len(d["mask"]), bool)
        if n_layouts:
            lays = np.unique(d["layout"])[:n_layouts]
            keep = np.isin(d["layout"], lays)
        idx = np.flatnonzero(keep); remap = -np.ones(len(keep), int); remap[idx] = np.arange(len(idx))
        rgb = d["rgb"][idx]
        if a.down > 1:
            n, h, w, c = rgb.shape
            rgb = rgb.reshape(n, h // a.down, a.down, w // a.down, a.down, c).mean(axis=(2, 4)).round().astype(np.uint8)
        parts.append(dict(rgb=rgb, sym=d["sym"][idx], mask=d["mask"][idx], hist=remap[d["hist"][idx]] + off, layout=d["layout"][idx]))
        off += len(idx)
    cat = {k: np.concatenate([q[k] for q in parts]) for k in parts[0]}
    return {k: torch.from_numpy(v) for k, v in cat.items()}


def sym_onehot(sym):                                  # (N, k, k, 3) uint8 -> (N, 20, k, k) float
    o = F.one_hot(sym[..., 0].long().clamp(max=10), 11); c = F.one_hot(sym[..., 1].long().clamp(max=5), 6)
    s = F.one_hot(sym[..., 2].long().clamp(max=2), 3)
    return torch.cat([o, c, s], -1).permute(0, 3, 1, 2).float()


def batch_x(D, idx):
    h = D["hist"][idx][:, -a.k:]                       # (B, k) frame indices, oldest first
    if a.model == "symcnn":
        x = sym_onehot(D["sym"][h.reshape(-1)])
        return x.reshape(len(idx), -1, *x.shape[-2:])
    x = D["rgb"][h.reshape(-1)].float().div_(255)      # (B*k, H, W, 3)
    x = x.permute(0, 3, 1, 2)
    return x.reshape(len(idx), -1, *x.shape[-2:])


tr = load(a.train, a.n_layouts); va = load(a.val)
tests = {t.split("=")[0]: load([t.split("=")[1]]) for t in a.test}
x0 = batch_x(tr, torch.arange(2))
if a.model == "cnn":
    net = CNN(x0.shape[1], x0.shape[-1])
elif a.model == "symcnn":
    net = SymCNN(x0.shape[1], x0.shape[-1])
else:
    net = nn.Sequential(nn.Flatten(), nn.Linear(x0[0].numel(), 3))
opt = torch.optim.Adam(net.parameters(), lr=1e-3)


@torch.no_grad()
def predict(D):
    net.eval(); out = []
    for i in range(0, len(D["mask"]), 1024):
        idx = torch.arange(i, min(i + 1024, len(D["mask"])))
        out.append(net(batch_x(D, idx)).argmax(1))
    pred = torch.cat(out)
    correct = D["mask"][torch.arange(len(pred)), pred]
    return pred, correct


t0 = time.time(); best, best_state, bad, hist = -1, None, 0, []
target = tr["mask"].float() / tr["mask"].float().sum(1, keepdim=True)
for ep in range(a.epochs):
    net.train(); perm = torch.randperm(len(tr["mask"])); tot = 0.0
    for i in range(0, len(perm), 256):
        idx = perm[i:i + 256]
        logp = F.log_softmax(net(batch_x(tr, idx)), 1)
        loss = -(target[idx] * logp).sum(1).mean()
        opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(idx)
    _, c = predict(va); acc = c.float().mean().item()
    hist.append({"epoch": ep + 1, "train_loss": tot / len(perm), "val_acc": acc, "t": round(time.time() - t0, 1)})
    print(f"  epoch {ep+1}: loss {tot/len(perm):.4f} val {acc:.4f} ({time.time()-t0:.0f}s)", flush=True)
    if acc > best:
        best, bad = acc, 0
        best_state = {k: v.clone() for k, v in net.state_dict().items()}
    else:
        bad += 1
        if bad >= a.patience:
            break
net.load_state_dict(best_state)
res = {"args": vars(a), "n_train": len(tr["mask"]), "best_val": best, "epochs_run": len(hist), "history": hist,
       "seconds": round(time.time() - t0, 1), "test": {}}
for name, D in tests.items():
    pred, c = predict(D)
    res["test"][name] = {"acc": c.float().mean().item(), "correct": c.int().tolist(), "layout": D["layout"].tolist(), "pred": pred.tolist()}
os.makedirs(os.path.dirname(a.out), exist_ok=True)
json.dump(res, open(a.out, "w"))
torch.save(best_state, a.out.replace(".json", ".pt"))
print(f"{os.path.basename(a.out)}: val {best:.3f} | " + " | ".join(f"{n} {v['acc']:.3f}" for n, v in res["test"].items())
      + f" | {len(hist)} epochs, {res['seconds']:.0f}s")
