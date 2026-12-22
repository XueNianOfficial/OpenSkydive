"""Hidden environment. Only screen() crosses to the policy, only clicks come back."""

import random

import numpy as np

from .display import DIRECTIONS, TILE, tile


def plus(p, d):
    return p[0] + d[0], p[1] + d[1]


def make_map(n, rng):
    cells = [(x, y) for x in range(n) for y in range(n)]
    adj = {c: set() for c in cells}
    edges = [
        (a, plus(a, d)) for a in cells for d in DIRECTIONS[1:3] if plus(a, d) in adj
    ]
    rng.shuffle(edges)
    parent = {c: c for c in cells}

    def root(x):
        while x != parent[x]:
            x = parent[x]
        return x

    for a, b in edges:
        if root(a) != root(b) or rng.random() < 0.65:
            parent[root(a)] = root(b)
            adj[a].add(b)
            adj[b].add(a)
    return adj


class Panel:
    def __init__(self, seed, n=8, jitter=15):
        rng = random.Random(seed)
        self.seed, self.jitter = seed, jitter
        self.adj = make_map(n, rng)
        self.pos = self.start = rng.choice(list(self.adj))
        # Hide all three destinations from the first view.
        x, y = self.pos
        far = [
            p
            for p in self.adj
            if max(abs(p[0] - x), abs(p[1] - y)) > 2
            and abs(p[0] - x) + abs(p[1] - y) >= 5
        ]
        self.roles = {p: i + 2 for i, p in enumerate(rng.sample(far, 3))}
        self.cargo = 1
        self.rejected = self.moves = 0
        self.collected = []
        self.tiles = {}

    def patch(self, p):
        kind = self.roles.get(p, 1 if p in self.adj else 0)
        exits = tuple(plus(p, d) in self.adj.get(p, ()) for d in DIRECTIONS)
        load = self.cargo if p == self.pos else 0
        # Random decorative texture is stable within a run; no location IDs rendered.
        key = (p, exits, load)
        if key not in self.tiles:
            rng = random.Random(f"{self.seed}-{p}")
            self.tiles[key] = tile(rng, kind, exits, load, self.jitter)
        return self.tiles[key]

    def screen(self):
        x, y = self.pos
        rows = [
            [self.patch((x + i, y + j)) for i in range(-2, 3)] for j in range(-2, 3)
        ]
        return np.vstack([np.hstack(row) for row in rows]).copy()

    def target(self, xy):
        return plus(self.pos, (xy[0] // TILE - 2, xy[1] // TILE - 2))

    def click(self, xy):
        dest = self.target(xy)
        if dest in self.adj[self.pos]:
            self.pos = dest
            self.moves += 1
        elif dest == self.pos and self.roles.get(dest) in (2, 3):
            self.cargo = self.roles[dest]
            self.collected.append(self.cargo)
        elif dest == self.pos and self.roles.get(dest) == 4 and self.cargo in (2, 3):
            self.cargo = 4
        else:
            self.rejected += 1

    def close_if_possible(self, xy):
        # Only the environment checks whether a closure would strand the agent.
        a, b = self.pos, self.target(xy)
        if b not in self.adj[a]:
            return False
        self.adj[a].remove(b)
        self.adj[b].remove(a)
        seen, queue = {a}, [a]
        while queue:
            for c in self.adj[queue.pop()] - seen:
                seen.add(c)
                queue.append(c)
        if b in seen:
            return True
        self.adj[a].add(b)
        self.adj[b].add(a)
        return False
