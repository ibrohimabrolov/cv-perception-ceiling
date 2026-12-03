"""Failure-case analysis.

1. Error decomposition: what share of the single-frame CNN's test errors fall on frames that NO single-frame rule can
   get right (aliased: the ceiling's best action is wrong there) vs frames a single-frame rule could solve.
2. An aliasing example: one egocentric view that occurs in two states needing different actions.
3. Closed-loop failures: a timeout (looping) episode and a lava death, re-simulated and drawn on the full map,
   plus the same layout run with the four-frame model.
Writes results/failure_cases.json and results/figures/fig4_aliasing.png, fig5_closed_loop_failures.png
"""
import json, glob
from collections import defaultdict
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from gridnav import Layout, DIRS, FWD, step_state, is_lava, optimal_mask
from models import CNN

R = "../results"; out = {}
ENV = {"simple": "MiniGrid-SimpleCrossingS9N1-v0", "lava1": "MiniGrid-LavaCrossingS9N1-v0", "lava2": "MiniGrid-LavaCrossingS9N2-v0"}
NAMES = ["left", "right", "forward"]

# ---------- 1. error decomposition
for t in ENV:
    c = json.load(open(f"{R}/ceil_{t}_v7_test.json"))
    ceil_hit = np.array(c["per_sample_ceiling_k1"], bool)
    rows = []
    for k in (1, 4):
        errs_alias, errs_solv, n = [], [], 0
        for p in sorted(glob.glob(f"{R}/runs/main_{t}_k{k}_s*.json")):
            if p.endswith("_closedloop.json"):
                continue
            corr = np.array(json.load(open(p))["test"]["test"]["correct"], bool)
            err = ~corr
            errs_alias.append((err & ~ceil_hit).sum()); errs_solv.append((err & ceil_hit).sum())
        tot = np.array(errs_alias) + np.array(errs_solv)
        rows.append({"k": k, "errors_per_seed": float(tot.mean()), "share_on_aliased_frames": float(np.mean(np.array(errs_alias) / tot)),
                     "aliased_frames_solved_share": float(1 - np.mean(errs_alias) / (~ceil_hit).sum()), "n_aliased_frames": int((~ceil_hit).sum()),
                     "n_test_frames": int(len(ceil_hit))})
    out[t] = rows
    print(t, " | ".join(f"k{r['k']}: {r['errors_per_seed']:.0f} errors/seed, {100*r['share_on_aliased_frames']:.0f}% on aliased frames, "
                         f"solves {100*r['aliased_frames_solved_share']:.0f}% of the {r['n_aliased_frames']} aliased frames" for r in rows))

# ---------- 2. aliasing example: same view, disjoint optimal sets (lava1 test)
d = np.load("../data/lava1_v7_test.npz")
groups = defaultdict(list)
for i, (s, m) in enumerate(zip(d["sym"], d["mask"])):
    groups[s.tobytes()].append(i)
example = None
for key, idx in sorted(groups.items(), key=lambda kv: -len(kv[1])):
    masks = d["mask"][idx]
    for a in range(len(idx)):
        for b in range(a + 1, len(idx)):
            if not (masks[a] & masks[b]).any() and masks[a][:2].any() and masks[b][:2].any():
                example = (idx[a], idx[b]); break
        if example: break
    if example: break


def replay_state(layout_seed, step, env_id, eps=0.25):
    """Rebuild the exact state of a dataset frame by replaying the generator's trajectory for that layout."""
    # the generator used one RNG for the whole split; replay the split up to this layout
    from gridnav import expert_trajectory
    rng = np.random.default_rng(2_000_000 + 7919)
    for seed in range(2_000_000, layout_seed + 1):
        lay = Layout(env_id, seed)
        traj = expert_trajectory(lay, eps, rng)
        if seed == layout_seed:
            return lay, traj[step][0]
        lay.close()


if example:
    fig, ax = plt.subplots(1, 3, figsize=(12, 4.2))
    ia, ib = example
    ax[0].imshow(d["rgb"][ia]); ax[0].set_title("the same 7×7 egocentric view\n(seen in both states)", fontsize=10); ax[0].axis("off")
    for j, i in enumerate((ia, ib)):
        lay, s = replay_state(int(d["layout"][i]), int(d["step"][i]), ENV["lava1"])
        lay.u.agent_pos, lay.u.agent_dir = (s[0], s[1]), s[2]
        full = lay.u.get_frame(highlight=True, tile_size=32)
        acts = ", ".join(NAMES[a] for a in np.flatnonzero(d["mask"][i]))
        ax[j + 1].imshow(full); ax[j + 1].axis("off")
        ax[j + 1].set_title(f"state {'AB'[j]}: layout {int(d['layout'][i])}\ncorrect action: {acts}", fontsize=10)
        lay.close()
    plt.tight_layout(); plt.savefig(f"{R}/figures/fig4_aliasing.png", dpi=150); plt.close()
    out["aliasing_example"] = {"frames": [int(ia), int(ib)], "group_size": len(groups[d["sym"][ia].tobytes()])}
    print("aliasing example saved")


# ---------- 3. closed-loop failures
def load_model(path):
    cfg = json.load(open(path))["args"]
    net = CNN(3 * cfg["k"], 28); net.load_state_dict(torch.load(path.replace(".json", ".pt"))); net.eval()
    return net, cfg["k"]


def prep(img):
    x = img.reshape(28, 2, 28, 2, 3).mean(axis=(1, 3)).round()
    return torch.from_numpy(x).float().div(255).permute(2, 0, 1)


def rollout(env_id, seed, net, k):
    lay = Layout(env_id, seed); g, s = lay.grid, lay.start
    path, frames, outcome = [s], [], "timeout"
    for _ in range(4 * g.width * g.height):
        _, img = lay.observe(s); frames.append(prep(img))
        hist = [frames[max(0, len(frames) - k + i)] for i in range(k)]
        with torch.no_grad():
            a = int(net(torch.cat(hist).unsqueeze(0)).argmax(1))
        if a == FWD:
            dx, dy = DIRS[s[2]]
            if is_lava(g, s[0] + dx, s[1] + dy):
                outcome = "lava"; path.append((s[0] + dx, s[1] + dy, s[2])); break
        s = step_state(g, *s, a); path.append(s)
        if lay.dist.get(s) == 0:
            outcome = "success"; break
    lay.u.agent_pos, lay.u.agent_dir = (lay.start[0], lay.start[1]), lay.start[2]
    full = lay.grid.render(32, lay.start[:2], lay.start[2])
    lay.close()
    return outcome, path, full


cases = []
for task, want in [("lava2", "timeout"), ("lava1", "lava")]:
    cl = json.load(open(f"{R}/runs/main_{task}_k1_s0_closedloop.json"))
    ep = next((e for e in cl["episodes"] if e["outcome"] == want), None)
    if ep:
        cases.append((task, ep["seed"], want))
fig, ax = plt.subplots(len(cases), 2, figsize=(9, 4.6 * len(cases)))
ax = np.atleast_2d(ax)
for r, (task, seed, want) in enumerate(cases):
    for c, k in enumerate((1, 4)):
        net, kk = load_model(f"{R}/runs/main_{task}_k{k}_s0.json")
        outcome, path, full = rollout(ENV[task], seed, net, kk)
        ax[r, c].imshow(full)
        xy = np.array([(p[0] * 32 + 16, p[1] * 32 + 16) for p in path], float)
        jitter = np.random.default_rng(0).normal(0, 2.5, xy.shape)
        ax[r, c].plot(xy[:, 0] + jitter[:, 0], xy[:, 1] + jitter[:, 1], "-", color="#FFD400", lw=1.6, alpha=0.85)
        ax[r, c].plot(*xy[-1], "o", color="#FF3B30" if outcome != "success" else "#34C759", ms=9)
        ax[r, c].set_title(f"{task}, layout {seed}, {kk} frame{'s' if kk > 1 else ''}: {outcome} after {len(path)-1} steps", fontsize=9)
        ax[r, c].axis("off")
        out.setdefault("closed_loop_cases", []).append({"task": task, "seed": seed, "k": kk, "outcome": outcome, "steps": len(path) - 1})
plt.tight_layout(); plt.savefig(f"{R}/figures/fig5_closed_loop_failures.png", dpi=150); plt.close()
json.dump(out, open(f"{R}/failure_cases.json", "w"), indent=1)
print(json.dumps(out.get("closed_loop_cases"), indent=0))
