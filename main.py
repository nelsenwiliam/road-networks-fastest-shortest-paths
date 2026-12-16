"""Fastest multi-source Dijkstra for the 32 Road Networks bounty.

Design choices, each picked by benchmarking against plainer variants
(tuple edges, tuple heap keys, CSR-by-sorting, parallel adjacency lists,
Dial buckets, list-index parsing) on synthetic maps shaped like the
hidden tests (largest, chains, dense parallel roads, grids, zero/small
weights) plus the public practice case:

- Parse by streaming ``map(int, data.split())`` through ``zip(it, it, it)``
  triples: int conversion and splitting run in C, and no flat int list or
  sliced copies are built.
- Edges are single ints ``(v << 20) | w`` (w <= 1_000_000 < 2**20) in
  per-node lists; heap keys are single ints ``(dist << 13) | node``
  (node < 5000 < 8192), pushed/popped with the C ``_heapq`` functions
  directly, avoiding the Python ``heapq`` module's compile cost.
- When the first sampled road lengths are all tiny (<= 16, the
  zero/small-weight maps), a dict of distance buckets plus a heap of the
  distinct bucket distances replaces per-improvement heap pushes.  The
  bucket method is exact for any weights, so sampling only affects speed.
- On very dense maps (many parallel roads) a settled bytearray lets the
  relaxation loop skip roads into settled nodes before any arithmetic.
- Reachable count and distance sum come from C loops at the end
  (``list.count`` / ``sum`` against the INF sentinel) instead of
  per-pop Python increments.
"""

from os import environ, listdir
from _heapq import heappush, heappop, heapify
from itertools import islice

INF = 1 << 62


def main():
    in_dir = environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = listdir(in_dir)[0]
    with open(in_dir + "/" + name, "rb") as fh:
        data = fh.read()

    push = heappush
    pop = heappop
    it = iter(map(int, data.split()))
    out_lines = []

    for _ in range(next(it)):
        n = next(it)
        m = next(it)
        s = next(it)
        hubs = [next(it) for _ in range(s)]
        adj = [[] for _ in range(n)]

        # Build adjacency, sampling the first road lengths: if they are
        # all tiny this map suits the bucket method below.
        sample = m if m < 128 else 128
        max_sampled = 0
        for u, v, w in islice(zip(it, it, it), sample):
            if w > max_sampled:
                max_sampled = w
            adj[u].append((v << 20) | w)
        for u, v, w in islice(zip(it, it, it), m - sample):
            adj[u].append((v << 20) | w)

        dist = [INF] * n
        for h in hubs:
            dist[h] = 0

        if max_sampled <= 16:
            # Bucket Dijkstra: one heap entry per distinct distance.
            buckets = {0: list(hubs)}
            pq = [0]
            while pq:
                d = pop(pq)
                nodes = buckets.pop(d, None)
                if nodes is None:
                    continue
                while nodes:
                    u = nodes.pop()
                    if dist[u] != d:
                        continue
                    for e in adj[u]:
                        nd = d + (e & 1048575)
                        v = e >> 20
                        if nd < dist[v]:
                            dist[v] = nd
                            if nd == d:
                                # Zero-length road: same bucket, which is
                                # being drained right now.
                                nodes.append(v)
                            else:
                                b = buckets.get(nd)
                                if b is None:
                                    buckets[nd] = [v]
                                    push(pq, nd)
                                else:
                                    b.append(v)
        elif m > 10 * n:
            # Dense map: skip roads into settled nodes early.
            done = bytearray(n)
            pq = list(hubs)
            heapify(pq)
            while pq:
                key = pop(pq)
                d = key >> 13
                u = key & 8191
                if done[u]:
                    continue
                done[u] = 1
                for e in adj[u]:
                    v = e >> 20
                    if not done[v]:
                        nd = d + (e & 1048575)
                        if nd < dist[v]:
                            dist[v] = nd
                            push(pq, (nd << 13) | v)
        else:
            pq = list(hubs)
            heapify(pq)
            while pq:
                key = pop(pq)
                d = key >> 13
                u = key & 8191
                if d != dist[u]:
                    continue
                for e in adj[u]:
                    nd = d + (e & 1048575)
                    v = e >> 20
                    if nd < dist[v]:
                        dist[v] = nd
                        push(pq, (nd << 13) | v)

        unreachable = dist.count(INF)
        total = sum(dist) - INF * unreachable
        out_lines.append(f"{n - unreachable} {total}")

    out_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
    with open(out_dir + "/" + out_name, "w") as fh:
        fh.write("\n".join(out_lines) + "\n")


main()
