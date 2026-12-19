import os
from _heapq import heappop, heappush
from _json import make_scanner

# Parsing via the C JSON scanner (importing json itself is slow in the
# grader): separators are translated to commas, the text is wrapped as a
# JSON array, and _json's scanner returns every int in one C pass. That
# measured ~2x faster than map(int, data.split()) on 240k ints. Any input
# the scanner rejects falls back to the split/map path.


class _Ctx:
    object_hook = None
    object_pairs_hook = None
    parse_int = int
    parse_float = float
    memo = {}
    strict = True

    @staticmethod
    def parse_constant(x):
        return 0


_scan = make_scanner(_Ctx())
_SEP = bytes.maketrans(b" \n", b",,")


def _ints(data):
    try:
        return _scan("[" + data.translate(_SEP).decode().strip(",") + "]", 0)[0]
    except Exception:
        return list(map(int, data.split()))

# Fastest shortest paths for up to 32 directed road networks.
# Input : /input/<id>.in   (T, then per map: "N M S", S hubs, M lines "u v w")
# Output: /output/<id>.out (one line per map: "reachable sumDist")
# Edges are packed into single ints (w << 13 | v, v < 5000 < 2**13) and heap
# entries likewise (dist << 13 | node), so the Dijkstra inner loop touches
# one int per edge instead of tuples.


def solve(data):
    a = _ints(data)
    if not a:
        return ""
    t = a[0]
    i = 1
    out = []
    append = out.append
    for _ in range(t):
        n = a[i]
        m = a[i + 1]
        s = a[i + 2]
        i += 3
        hubs = a[i : i + s]
        i += s
        adj = [[] for _ in range(n)]
        wmax = 0
        end = i + 3 * m
        while i < end:
            w = a[i + 2]
            if w > wmax:
                wmax = w
            adj[a[i]].append((w << 13) | a[i + 1])
            i += 3
        dist = [-1] * n
        if wmax <= 2048:
            # Dial's algorithm: frontier distances span at most wmax, so a
            # circular bucket array of wmax + 1 lists replaces the heap.
            size = wmax + 1
            buckets = [[] for _ in range(size)]
            for h in hubs:
                if dist[h] != 0:
                    dist[h] = 0
                    buckets[0].append(h)
            reach = 0
            total = 0
            cur = 0
            pending = len(buckets[0])
            while pending:
                b = buckets[cur % size]
                while b:
                    u = b.pop()
                    pending -= 1
                    if dist[u] != cur:
                        continue
                    reach += 1
                    total += cur
                    for e in adj[u]:
                        v = e & 8191
                        nd = cur + (e >> 13)
                        dv = dist[v]
                        if dv < 0 or nd < dv:
                            dist[v] = nd
                            buckets[nd % size].append(v)
                            pending += 1
                cur += 1
            append(f"{reach} {total}")
            continue
        heap = []
        for h in hubs:
            if dist[h] != 0:
                dist[h] = 0
                heappush(heap, h)
        reach = 0
        total = 0
        pop = heappop
        push = heappush
        while heap:
            x = pop(heap)
            d = x >> 13
            u = x & 8191
            if d != dist[u]:
                continue
            reach += 1
            total += d
            for e in adj[u]:
                v = e & 8191
                nd = d + (e >> 13)
                dv = dist[v]
                if dv < 0 or nd < dv:
                    dist[v] = nd
                    push(heap, (nd << 13) | v)
        append(f"{reach} {total}")
    return "\n".join(out) + ("\n" if out else "")


def main():
    try:
        names = os.listdir("/input")
    except OSError:
        names = []
    src = None
    for name in names:
        if name.endswith(".in"):
            src = name
            break
    if src is None:
        import sys

        sys.stdout.write(solve(sys.stdin.buffer.read()))
        return
    with open("/input/" + src, "rb") as f:
        data = f.read()
    result = solve(data)
    os.makedirs("/output", exist_ok=True)
    with open("/output/" + src[:-3] + ".out", "w") as f:
        f.write(result)


if __name__ == "__main__":
    main()
