"""Model of the CUDA all-reduce schedules in src/allreduce_bench.cu, run on the CPU.

It replays the exact issue order of copies and reduce kernels, the two streams per GPU, and every event
record/wait, then checks two things:
  1. races: every pair of operations that touch overlapping memory (at least one writing) on different
     streams is ordered by stream order + events (vector clocks give the happens-before relation);
  2. results: executing the operations in issue order leaves every rank with the full sum.
Because (1) holds, any execution order the GPU picks gives the same result as (2).

  python3 tools/check_schedule.py
"""
import itertools
import sys


class Sim:
    def __init__(self, n, count, chunk, slots=4, max_count=None):
        self.n, self.count, self.slots = n, count, slots
        max_count = max_count or count
        seg = -(-max_count // n)
        self.chunk = seg if chunk == 0 or chunk > seg else chunk
        self.max_chunks = -(-seg // self.chunk)
        self.streams = [f"cp{r}" for r in range(n)] + [f"rd{r}" for r in range(n)]
        self.sidx = {s: i for i, s in enumerate(self.streams)}
        self.svc = {s: [0] * len(self.streams) for s in self.streams}  # vector clock per stream
        self.events = {}
        self.ops = []  # (stream, vc, reads, writes, fn)
        self.ready_set = [[False] * (n * self.max_chunks) for _ in range(n)]
        self.slot_used = [[False] * slots for _ in range(n)]
        self.slot_counter = [0] * n
        self.data = [[float((i * 7 + 3 * r) % 1000 + r) for i in range(count)] for r in range(n)]
        self.tmp = [[0.0] * (slots * self.chunk) for _ in range(n)]

    # --- CUDA stream/event semantics
    def record(self, ev, s):
        self.events[ev] = list(self.svc[s])

    def wait(self, s, ev):
        if ev in self.events:
            self.svc[s] = [max(a, b) for a, b in zip(self.svc[s], self.events[ev])]

    def op(self, s, reads, writes, fn):
        vc = list(self.svc[s])
        vc[self.sidx[s]] += 1
        self.svc[s] = vc
        self.ops.append((s, vc, reads, writes, fn))

    # --- the schedule, mirroring recv_chunk / ring_allreduce / naive_allreduce
    def recv_chunk(self, r, src, off, ln, idx, reduce):
        if self.ready_set[src][idx]:
            self.wait(f"cp{r}", ("ready", src, idx))
        if not reduce:
            def f(r=r, src=src, off=off, ln=ln):
                self.data[r][off:off + ln] = self.data[src][off:off + ln]
            self.op(f"cp{r}", [("d", src, off, ln)], [("d", r, off, ln)], f)
            self.record(("ready", r, idx), f"cp{r}")
            self.ready_set[r][idx] = True
            return
        slot = self.slot_counter[r] % self.slots
        self.slot_counter[r] += 1
        boff = slot * self.chunk
        if self.slot_used[r][slot]:
            self.wait(f"cp{r}", ("free", r, slot))

        def cp(r=r, src=src, off=off, ln=ln, boff=boff):
            self.tmp[r][boff:boff + ln] = self.data[src][off:off + ln]
        self.op(f"cp{r}", [("d", src, off, ln)], [("t", r, boff, ln)], cp)
        self.record(("copied", r, slot), f"cp{r}")
        self.wait(f"rd{r}", ("copied", r, slot))

        def add(r=r, off=off, ln=ln, boff=boff):
            for i in range(ln):
                self.data[r][off + i] += self.tmp[r][boff + i]
        self.op(f"rd{r}", [("t", r, boff, ln), ("d", r, off, ln)], [("d", r, off, ln)], add)
        self.record(("free", r, slot), f"rd{r}")
        self.slot_used[r][slot] = True
        self.record(("ready", r, idx), f"rd{r}")
        self.ready_set[r][idx] = True

    def ring(self):
        n, count = self.n, self.count
        seg = -(-count // n)
        for phase in range(2):
            reduce = phase == 0
            for t in range(n - 1):
                for r in range(n):
                    src = (r - 1) % n
                    s = (r - 1 - t) % n if reduce else (r - t) % n
                    lo, hi = min(count, s * seg), min(count, (s + 1) * seg)
                    for ci, off in enumerate(range(lo, hi, self.chunk)):
                        self.recv_chunk(r, src, off, min(self.chunk, hi - off), s * self.max_chunks + ci, reduce)

    def naive(self):
        n, count = self.n, self.count
        for q in range(1, n):
            for ci, off in enumerate(range(0, count, self.chunk)):
                self.recv_chunk(0, q, off, min(self.chunk, count - off), ci % (n * self.max_chunks), True)
        for q in range(1, n):
            for ci, off in enumerate(range(0, count, self.chunk)):
                self.recv_chunk(q, 0, off, min(self.chunk, count - off), ci % (n * self.max_chunks), False)

    # --- checks
    def races(self):
        def hb(a, b):  # a happens before b
            return a[1][self.sidx[a[0]]] <= b[1][self.sidx[a[0]]]

        def overlap(x, y):
            return x[0] == y[0] and x[1] == y[1] and x[2] < y[2] + y[3] and y[2] < x[2] + x[3]

        bad = 0
        for a, b in itertools.combinations(self.ops, 2):
            if a[0] == b[0]:
                continue
            conflict = any(overlap(w, m) for w in a[3] for m in b[2] + b[3]) or \
                any(overlap(w, m) for w in b[3] for m in a[2])
            if conflict and not (hb(a, b) or hb(b, a)):
                bad += 1
        return bad

    def run_and_check(self):
        for op in self.ops:
            op[4]()
        want = [sum(float((i * 7 + 3 * q) % 1000 + q) for q in range(self.n)) for i in range(self.count)]
        return sum(self.data[r][i] != want[i] for r in range(self.n) for i in range(self.count))


def main():
    fails = 0
    cases = 0
    for algo in ("ring", "naive"):
        for n in (2, 3, 4, 5):
            for count in (1, 2, 3, 7, 16, 31, 64):
                for chunk in (1, 3, 4, 0):
                    s = Sim(n, count, chunk, max_count=64)
                    getattr(s, algo)()
                    races, wrong = s.races(), s.run_and_check()
                    cases += 1
                    if races or wrong:
                        fails += 1
                        print(f"FAIL {algo} n={n} count={count} chunk={chunk}: {races} races, {wrong} wrong values")
    print(f"{cases} cases, {fails} failures")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
