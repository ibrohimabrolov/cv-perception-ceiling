"""Unit tests for the BFS labels (proposal milestone: labels checked before any training).

1. Every non-goal reachable state has at least one optimal action.
2. Every optimal action lowers the BFS distance by exactly one; every other action does not.
3. Following optimal actions from the start always reaches the goal in exactly dist(start) steps, never entering lava.
4. A hand-checked case: the agent standing next to the goal and facing it must have 'forward' as its only optimal action.
"""
import numpy as np
from gridnav import Layout, optimal_mask, step_state, DIRS, FWD, is_lava

ENVS = ["MiniGrid-SimpleCrossingS9N1-v0", "MiniGrid-LavaCrossingS9N1-v0", "MiniGrid-LavaCrossingS9N2-v0", "MiniGrid-LavaCrossingS11N5-v0"]
rng = np.random.default_rng(0)
n_states = 0
for env_id in ENVS:
    for seed in range(25):
        lay = Layout(env_id, seed)
        g, dist = lay.grid, lay.dist
        for s, d0 in dist.items():
            if d0 == 0:
                continue
            m = optimal_mask(g, dist, s)
            assert m.any(), (env_id, seed, s)
            for a in range(3):
                t = step_state(g, *s, a)
                assert (dist.get(t, 10**9) == d0 - 1) == m[a]
            n_states += 1
        # greedy optimal rollout
        s = lay.start
        for _ in range(dist[s]):
            a = int(rng.choice(np.flatnonzero(optimal_mask(g, dist, s))))
            if a == FWD:
                dx, dy = DIRS[s[2]]
                assert not is_lava(g, s[0] + dx, s[1] + dy)
            s = step_state(g, *s, a)
        assert dist[s] == 0, "optimal rollout did not reach the goal"
        # hand-checked case: cell left of the goal, facing east
        gx, gy = lay.goal
        s_adj = (gx - 1, gy, 0)
        if s_adj in dist:
            assert list(optimal_mask(g, dist, s_adj)) == [False, False, True]
        lay.close()
print(f"all label tests passed: {len(ENVS)} tasks x 25 layouts, {n_states} states checked")
