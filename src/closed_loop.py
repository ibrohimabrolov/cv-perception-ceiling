"""Closed-loop test: run a trained CNN greedily as a navigation policy on unseen layouts.

Episode ends at the goal (success), on entering lava (death) or after 4*W*H steps (timeout).
SPL (Anderson et al., 2018) = success * shortest / max(shortest, steps taken), with shortest = BFS action count.
Usage: python closed_loop.py ENV_ID MODEL.json [N_LAYOUTS]
"""
import json, sys
import numpy as np
import torch
from gridnav import Layout, DIRS, FWD, step_state, is_lava

env_id, model_json = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 100
torch.set_num_threads(1)
cfg = json.load(open(model_json))["args"]
k, down = cfg["k"], cfg.get("down", 2)
from models import CNN
first = Layout(env_id, 3_000_000)
_, img = first.observe(first.start)
hw = img.shape[0] // down
net = CNN(3 * k, hw)
net.load_state_dict(torch.load(model_json.replace(".json", ".pt")))
net.eval()


def prep(img):
    h, w, c = img.shape
    x = img.reshape(h // down, down, w // down, down, c).mean(axis=(1, 3)).round()
    return torch.from_numpy(x).float().div(255).permute(2, 0, 1)


res = []
for seed in range(3_000_000, 3_000_000 + n):          # unseen layout range, disjoint from train/val/test
    lay = Layout(env_id, seed)
    g, s = lay.grid, lay.start
    shortest = lay.dist[s]
    frames, outcome, steps = [], "timeout", 0
    for steps in range(1, 4 * g.width * g.height + 1):
        _, img = lay.observe(s)
        frames.append(prep(img))
        hist = [frames[max(0, len(frames) - k + i)] for i in range(k)]
        with torch.no_grad():
            a = int(net(torch.cat(hist).unsqueeze(0)).argmax(1))
        if a == FWD:
            dx, dy = DIRS[s[2]]
            if is_lava(g, s[0] + dx, s[1] + dy):
                outcome = "lava"; break
        s = step_state(g, *s, a)
        if lay.dist.get(s) == 0:
            outcome = "success"; break
    succ = outcome == "success"
    res.append({"seed": seed, "outcome": outcome, "steps": steps, "shortest": shortest,
                "spl": (shortest / max(shortest, steps)) if succ else 0.0})
    lay.close()
out = {"env": env_id, "model": model_json, "k": k, "episodes": res,
       "success": float(np.mean([r["outcome"] == "success" for r in res])),
       "lava": float(np.mean([r["outcome"] == "lava" for r in res])),
       "timeout": float(np.mean([r["outcome"] == "timeout" for r in res])),
       "spl": float(np.mean([r["spl"] for r in res]))}
json.dump(out, open(model_json.replace(".json", f"_closedloop.json"), "w"))
print(f"{model_json.split('/')[-1]}: success {out['success']:.2f} | lava {out['lava']:.2f} | timeout {out['timeout']:.2f} | SPL {out['spl']:.3f}")
