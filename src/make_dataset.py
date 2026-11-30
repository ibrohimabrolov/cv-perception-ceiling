"""Generate one dataset split: noisy-expert trajectories with BFS labels and egocentric frames.

Output .npz:
  rgb   (N, 8k, 8k, 3) uint8   egocentric RGB frame (Minigrid point-of-view render, 8 px per tile)
  sym   (N, k, k, 3)  uint8    symbolic view (object, colour, state) - used for exact ceilings
  mask  (N, 3)        bool     set of shortest-path actions (left, right, forward)
  hist  (N, 4)        int32    indices of the frames t-3..t in this file (start of episode repeated)
  layout (N,)         int32    environment seed (the unit for splits and bootstrap)
  step  (N,)          int16    step index within the episode
Usage: python make_dataset.py ENV_ID VIEW SEED_START N_LAYOUTS EPS OUT.npz
"""
import sys, time
import numpy as np
from gridnav import Layout, expert_trajectory

env_id, view, s0, n, eps, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5]), sys.argv[6]
rgb_on = "--no-rgb" not in sys.argv
rng = np.random.default_rng(s0 + 7919)
R, S, M, H, L, T = [], [], [], [], [], []
t0 = time.time()
for seed in range(s0, s0 + n):
    lay = Layout(env_id, seed, view)
    traj = expert_trajectory(lay, eps, rng)
    first = len(S)
    for k, (s, mask) in enumerate(traj):
        sym, img = lay.observe(s, rgb=rgb_on)
        S.append(sym); M.append(mask); L.append(seed); T.append(k)
        if rgb_on:
            R.append(img)
        idx = first + k
        H.append([max(first, idx - 3), max(first, idx - 2), max(first, idx - 1), idx])
    lay.close()
arrs = dict(sym=np.stack(S), mask=np.stack(M), hist=np.array(H, np.int32), layout=np.array(L, np.int32), step=np.array(T, np.int16))
if rgb_on:
    arrs["rgb"] = np.stack(R)
np.savez_compressed(out, **arrs, env=env_id, view=view, eps=eps)
print(f"{out}: {len(S)} frames from {n} layouts ({len(S)/n:.1f} per episode) in {time.time()-t0:.0f}s")
