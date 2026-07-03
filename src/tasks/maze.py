"""Maze task — the non-shortcuttable, 2D home for the convergence-halt fix (à la Deep Thinking nets).

Solve a perfect maze: predict the shortest-path cells from start to goal. Difficulty = path length
(~maze size), so a 2D recurrent solver needs iterations proportional to path length — depth-bound, and
the goal is NOT a findable fixed point (you must propagate the path). Train on small mazes, test on
bigger ones (iteration-count generalization). The natural stop is convergence (the solution map stops
changing), an operator-produced, extrapolation-safe halt.
"""
from __future__ import annotations
from collections import deque
import numpy as np
import torch


def gen_maze(N, rng):
    """Perfect maze on an N×N grid (N odd) via iterative recursive-backtracker.
    Returns grid (1=wall,0=open), start, goal, and the shortest-path cell list."""
    grid = np.ones((N, N), dtype=np.int64)
    sx, sy = 1, 1
    grid[sx, sy] = 0
    stack = [(sx, sy)]
    while stack:
        cx, cy = stack[-1]
        nbrs = []
        for dx, dy in ((0, 2), (0, -2), (2, 0), (-2, 0)):
            nx, ny = cx + dx, cy + dy
            if 1 <= nx < N - 1 and 1 <= ny < N - 1 and grid[nx, ny] == 1:
                nbrs.append((nx, ny, dx, dy))
        if nbrs:
            nx, ny, dx, dy = nbrs[rng.randint(len(nbrs))]
            grid[cx + dx // 2, cy + dy // 2] = 0
            grid[nx, ny] = 0
            stack.append((nx, ny))
        else:
            stack.pop()
    start, goal = (1, 1), (N - 2, N - 2)
    # BFS shortest path
    prev = {start: None}
    q = deque([start])
    while q:
        c = q.popleft()
        if c == goal:
            break
        cx, cy = c
        for dx, dy in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            nx, ny = cx + dx, cy + dy
            if 0 <= nx < N and 0 <= ny < N and grid[nx, ny] == 0 and (nx, ny) not in prev:
                prev[(nx, ny)] = c
                q.append((nx, ny))
    path = []
    c = goal
    while c is not None:
        path.append(c)
        c = prev.get(c)
    return grid, start, goal, path[::-1]


class Maze:
    name = "maze"
    n_classes = 2          # per-cell: on-path vs not

    def __init__(self, n=None):
        self.n = n

    def sample(self, batch_size, N=9, seed=None):
        """Returns (x, y, pathlen): x (B,3,N,N) channels [open, start, goal]; y (B,N,N) path map {0,1}."""
        rng = np.random.RandomState(seed)
        x = np.zeros((batch_size, 3, N, N), dtype=np.float32)
        y = np.zeros((batch_size, N, N), dtype=np.int64)
        plens = np.zeros(batch_size, dtype=np.int64)
        for b in range(batch_size):
            grid, start, goal, path = gen_maze(N, rng)
            x[b, 0] = (grid == 0).astype(np.float32)        # open cells
            x[b, 1, start[0], start[1]] = 1.0
            x[b, 2, goal[0], goal[1]] = 1.0
            for (cx, cy) in path:
                y[b, cx, cy] = 1
            plens[b] = len(path)
        return (torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(plens))


def render(x, y=None, pred=None):
    """ASCII render of one maze (x: (3,N,N))."""
    N = x.shape[-1]
    open_, st, go = x[0], x[1], x[2]
    out = []
    for i in range(N):
        row = []
        for j in range(N):
            if st[i, j] > 0:
                row.append("S")
            elif go[i, j] > 0:
                row.append("G")
            elif open_[i, j] == 0:
                row.append("#")
            elif pred is not None and pred[i, j] > 0:
                row.append("*")
            elif y is not None and y[i, j] > 0:
                row.append(".")
            else:
                row.append(" ")
        out.append("".join(row))
    return "\n".join(out)
