"""Simulation and *offline* shortest-path oracle. The planner never calls the oracle."""
from collections import deque
from dataclasses import dataclass
import random


def graph(side, rng):
    """Randomly labeled bidirectional grid, with a random button color per local exit."""
    n = side ** 2
    nodes = list(range(n))
    rng.shuffle(nodes)
    edges = [(nodes[i], nodes[j]) for i in range(n)
             for j in (i + 1, i + side) if j < n and not (j == i+1 and j % side == 0)]
    rng.shuffle(edges)
    parent = list(range(n))
    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i
    adj = [[] for _ in nodes]
    for a, b in edges:
        u, v = root(a), root(b)
        if u != v or rng.random() < .62:
            parent[u] = v
            adj[a].append(b)
            adj[b].append(a)
    for row in adj:
        row.extend([-1] * (4 - len(row)))
        rng.shuffle(row)
    return adj


def distances(adj, end):
    d = [float("inf")] * len(adj)
    d[end] = 0
    queue = deque([end])
    while queue:
        x = queue.popleft()
        for y in adj[x]:
            if y >= 0 and d[y] > d[x]+1:
                d[y] = d[x]+1
                queue.append(y)
    return d


def close(adj, a, b):
    rows = [row.copy() for row in adj]
    rows[a][rows[a].index(b)] = -1
    rows[b][rows[b].index(a)] = -1
    return rows


def best(adj, pos, d):
    return [i for i, nxt in enumerate(adj[pos]) if nxt >= 0 and d[nxt] < d[pos]]


@dataclass
class Case:
    adj: list
    start: int
    # Three bindings supplied as individual user selections, not as node labels.
    bindings: tuple
    switch: int
    order: list


def cases(count, side=7, seed=7401):
    """Require a unique prefix, contradictory first moves after the fork, and
    an alternative route after blocking the unique first return edge in both arms."""
    rng = random.Random(seed)
    produced = 0
    while produced < count:
        adj = graph(side, rng)
        start, a, b, home = rng.sample(range(len(adj)), 4)
        da, db, dh = [distances(adj, v) for v in (a, b, home)]
        switch = rng.randint(2, 5)
        if da[start] < switch + 3 or min(dh[a], dh[b]) < 4:
            continue
        pos = start
        for _ in range(switch):
            options = best(adj, pos, da)
            if len(options) != 1:
                break
            pos = adj[pos][options[0]]
        else:
            if db[pos] < 3 or set(best(adj, pos, da)) & set(best(adj, pos, db)):
                continue
            for station in (a, b):
                choices = best(adj, station, dh)
                if len(choices) != 1:
                    break
                updated = close(adj, station, adj[station][choices[0]])
                if distances(updated, home)[station] == float("inf"):
                    break
            else:
                produced += 1
                yield Case(adj, start, (a, b, home), switch, rng.sample(range(3), 3))
