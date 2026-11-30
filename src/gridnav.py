"""Minigrid helpers: BFS shortest-path labels, egocentric observations and noisy-expert trajectories.

Actions: 0 = turn left, 1 = turn right, 2 = move forward (Minigrid's own numbering).
State: (x, y, d) with d = 0 east, 1 south, 2 west, 3 north.
"""
from collections import deque, defaultdict

import gymnasium as gym
import minigrid  # noqa: F401  (registers the environments)
import numpy as np

LEFT, RIGHT, FWD = 0, 1, 2
DIRS = [(1, 0), (0, 1), (-1, 0), (0, -1)]


def passable(grid, x, y):
    c = grid.get(x, y)
    return c is None or c.type == "goal"


def is_lava(grid, x, y):
    c = grid.get(x, y)
    return c is not None and c.type == "lava"


def step_state(grid, x, y, d, a):
    """Deterministic forward model. Walls block; lava is treated as impassable for planning."""
    if a == LEFT:
        return x, y, (d - 1) % 4
    if a == RIGHT:
        return x, y, (d + 1) % 4
    dx, dy = DIRS[d]
    if passable(grid, x + dx, y + dy):
        return x + dx, y + dy, d
    return x, y, d


def bfs_dist(grid, goal):
    """Number of actions from every (x, y, d) to the goal (reverse BFS over the forward model)."""
    states = [(x, y, d) for x in range(grid.width) for y in range(grid.height) for d in range(4) if passable(grid, x, y)]
    preds = defaultdict(list)
    for s in states:
        for a in (LEFT, RIGHT, FWD):
            t = step_state(grid, *s, a)
            if t != s:
                preds[t].append(s)
    dist, q = {}, deque()
    for d in range(4):
        dist[(goal[0], goal[1], d)] = 0
        q.append((goal[0], goal[1], d))
    while q:
        t = q.popleft()
        for s in preds[t]:
            if s not in dist:
                dist[s] = dist[t] + 1
                q.append(s)
    return dist


def optimal_mask(grid, dist, s):
    """3-bit mask of the actions that start a shortest path from state s."""
    d0 = dist[s]
    return np.array([dist.get(step_state(grid, *s, a), 10**9) == d0 - 1 for a in (LEFT, RIGHT, FWD)], dtype=bool)


def find_goal(grid):
    for x in range(grid.width):
        for y in range(grid.height):
            c = grid.get(x, y)
            if c is not None and c.type == "goal":
                return x, y
    raise ValueError("no goal")


class Layout:
    """One procedurally generated maze (one environment seed) with its BFS table."""

    def __init__(self, env_id, seed, view=7):
        self.env = gym.make(env_id, agent_view_size=view)
        self.u = self.env.unwrapped
        self.env.reset(seed=seed)
        self.grid = self.u.grid
        self.goal = find_goal(self.grid)
        self.dist = bfs_dist(self.grid, self.goal)
        self.start = (int(self.u.agent_pos[0]), int(self.u.agent_pos[1]), int(self.u.agent_dir))

    def observe(self, s, rgb=True, tile=8):
        """Egocentric observation at state s: symbolic (k, k, 3) and, optionally, RGB (8k, 8k, 3)."""
        self.u.agent_pos = (s[0], s[1])
        self.u.agent_dir = s[2]
        sym = self.u.gen_obs()["image"].astype(np.uint8)
        img = self.u.get_pov_render(tile_size=tile).astype(np.uint8) if rgb else None
        return sym, img

    def close(self):
        self.env.close()


def expert_trajectory(layout, eps, rng, max_steps=None):
    """Shortest-path expert that takes a uniformly random action with probability eps.
    The episode ends at the goal, when a random move enters lava, or after max_steps."""
    g = layout.grid
    max_steps = max_steps or 4 * g.width * g.height
    s, traj = layout.start, []
    for _ in range(max_steps):
        if s not in layout.dist or layout.dist[s] == 0:
            break
        mask = optimal_mask(g, layout.dist, s)
        traj.append((s, mask))
        if rng.random() < eps:
            a = int(rng.integers(3))
        else:
            a = int(rng.choice(np.flatnonzero(mask)))
        if a == FWD:
            dx, dy = DIRS[s[2]]
            if is_lava(g, s[0] + dx, s[1] + dy):
                break                      # a learning agent would die here: stop the episode
        s = step_state(g, *s, a)
    return traj
