"""Small helpers for the demo notebook: load a trained model, run it on a maze, draw what it did."""
import json
import numpy as np
import torch
import matplotlib.pyplot as plt
from gridnav import Layout, DIRS, FWD, step_state, is_lava, optimal_mask
from models import CNN

ACTIONS = ["left", "right", "forward"]


def load_model(run_json):
    cfg = json.load(open(run_json))["args"]
    net = CNN(3 * cfg["k"], 28)
    net.load_state_dict(torch.load(run_json.replace(".json", ".pt"), map_location="cpu"))
    net.eval()
    return net, cfg["k"]


def prep(img):
    """56x56 RGB view -> 28x28 tensor, exactly as in training."""
    x = img.reshape(28, 2, 28, 2, 3).mean(axis=(1, 3)).round()
    return torch.from_numpy(x).float().div(255).permute(2, 0, 1)


def rollout(env_id, seed, net, k):
    """Run the model greedily on one maze. Returns outcome, path, the views it saw and its decisions."""
    lay = Layout(env_id, seed)
    g, s = lay.grid, lay.start
    path, frames, views, log, outcome = [s], [], [], [], "timeout"
    for _ in range(4 * g.width * g.height):
        _, img = lay.observe(s)
        frames.append(prep(img)); views.append(img)
        hist = [frames[max(0, len(frames) - k + i)] for i in range(k)]
        with torch.no_grad():
            a = int(net(torch.cat(hist).unsqueeze(0)).argmax(1))
        log.append((a, optimal_mask(g, lay.dist, s)))
        if a == FWD:
            dx, dy = DIRS[s[2]]
            if is_lava(g, s[0] + dx, s[1] + dy):
                outcome = "lava"; path.append((s[0] + dx, s[1] + dy, s[2])); break
        s = step_state(g, *s, a); path.append(s)
        if lay.dist.get(s) == 0:
            outcome = "success"; break
    full = lay.grid.render(32, lay.start[:2], lay.start[2])
    shortest = lay.dist[lay.start]
    lay.close()
    return {"outcome": outcome, "path": path, "map": full, "views": views, "log": log, "shortest": shortest}


def draw_path(ax, r, title):
    ax.imshow(r["map"])
    xy = np.array([(p[0] * 32 + 16, p[1] * 32 + 16) for p in r["path"]], float)
    xy += np.random.default_rng(0).normal(0, 2.5, xy.shape)
    ax.plot(xy[:, 0], xy[:, 1], "-", color="#FFD400", lw=1.6)
    ax.plot(*xy[-1], "o", ms=9, color="#34C759" if r["outcome"] == "success" else "#FF3B30")
    ax.set_title(f"{title}\n{r['outcome']} after {len(r['path']) - 1} steps (shortest: {r['shortest']})", fontsize=10)
    ax.axis("off")


def show_views(r, n=6):
    """First n egocentric views with the model's action and the correct actions."""
    n = min(n, len(r["views"]))
    fig, ax = plt.subplots(1, n, figsize=(2.3 * n, 2.8))
    for i in range(n):
        a, mask = r["log"][i]
        ok = mask[a]
        ax[i].imshow(r["views"][i]); ax[i].axis("off")
        ax[i].set_title(f"step {i}\nmodel: {ACTIONS[a]} {'✓' if ok else '✗'}\ncorrect: {'/'.join(ACTIONS[j] for j in np.flatnonzero(mask))}",
                        fontsize=8, color="black" if ok else "#C0392B")
    plt.tight_layout(); plt.show()
