"""Optional checks for synchronous, homogeneous CUDA Graph replays in one export.

Some hardware traces reuse grid IDs across launches of the same executable.
Only use this after the normal API, range and role checks, and report partial
measurements only. Unsupported launch structures fail closed.
"""

from collections import defaultdict
from itertools import pairwise

from .device_overlap_audit import require

SIGNATURE = ("demangledName", "gridX", "gridY", "gridZ", "blockX", "blockY", "blockZ")


class GridReplays:
    def __init__(self, apis, strings):
        self.apis = apis
        self.strings = strings
        self.grids = {}
        self.graphs = defaultdict(dict)
        self.by_launch = {}
        self.reuse = 0

    def observe(
        self, ctx, stream, corr, graph, node, grid, role, start, end, signature
    ):
        require(type(grid) is int and grid > 0, "positive replay grid ID required")
        key = (ctx, grid)
        if not graph and not node:
            require(key not in self.grids, "duplicate scoped grid ID")
            self.grids[key] = None
            return
        # 'role' was obtained only by a unique successful correlated launch
        # inside a closed homogeneous graph marker on that exact thread.
        require(
            graph and node and role in ("reader", "qwen") and corr in self.apis,
            "unverified graph launch or child in replay mode",
        )
        name, *shape = signature
        require(
            type(name) is int
            and self.strings.get(name)
            and len(shape) == 6
            and all(type(n) is int and n > 0 for n in shape),
            "missing graph kernel signature",
        )
        identity = (graph, node, stream, role, tuple(signature))
        if key in self.grids:
            require(self.grids[key] == identity, "conflicting scoped grid identity")
            self.reuse += 1
        else:
            self.grids[key] = identity
        family = (ctx, graph)
        require(
            self.by_launch.setdefault(corr, family) == family,
            "one graph API binds multiple graphs",
        )
        launches = self.graphs[family]
        children = launches.setdefault(corr, {})
        require(node not in children, "duplicate child of one graph launch")
        children[node] = (grid, identity, start, end)

    def finish(self):
        repeated = 0
        for launches in self.graphs.values():
            ordered = sorted(launches, key=lambda corr: self.apis[corr][0][0])
            first = launches[ordered[0]]
            repeated += len(first) if len(ordered) > 1 else 0
            for corr in ordered:
                children = launches[corr]
                require(
                    first.keys() == children.keys()
                    and all(first[n][:2] == children[n][:2] for n in first),
                    "inconsistent graph replay node set",
                )
            for prev, curr in pairwise(ordered):
                start, _, tid, *_ = self.apis[curr][0]
                _, end, prior_tid, *_ = self.apis[prev][0]
                require(
                    tid == prior_tid
                    and end <= start
                    and max(run[3] for run in launches[prev].values()) <= start,
                    "unsynchronized graph replay",
                )
        require(self.reuse > 0, "no repeated graph grids")
        return {
            "distinct_graphs": len(self.graphs),
            "successful_replays": len(self.by_launch),
            "repeated_grids": repeated,
            "subsequent_executions": self.reuse,
        }
