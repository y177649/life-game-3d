"""Counter: build the quiet state for block height n.  usage: t5_quiet.py n [variant]"""
import sys, time
from ca import *
CT = SPEC['counter']; T0 = CT['T0']; INP = CT['inputs']; PAT = CT['pattern']
LO, HI = [-400, -380, -2680], [190, 210, 350]
CELLS = {d: [unpack(x) for x in SHIP[d]] for d in SHIP}

def entry(line, lo=LO, hi=HI, depth=45):
    """slot 0 is inserted at the first time its phase-0 anchor is at most `depth` inside the face it enters by"""
    d, t, q = line; i = [abs(v) for v in d].index(1)
    face = lo[i] if d[i] > 0 else hi[i]
    # anchor position along d at time T: q + 0.75 (T-t) d ;   want face + depth*d
    return int(np.ceil(t + (face + depth * d[i] - q[i]) * d[i] / 0.75))

def block(n): return pack(np.array(CT['block']) + [0, 0, 15 * n])

class Counter:
    def __init__(self, n=None, snap=None, lo=LO, hi=HI, depth=45, fill=None):
        self.ent = {k: entry(l, lo, hi, depth) for k, l in INP.items()}
        if snap is None:
            c = np.concatenate([pack(g) for g in CT['guns']] + [block(n)])
            assert len(np.unique(c)) == len(c)
            self.w = World(c, T0, lo, hi)
            self.prefilled = {}
            if fill:
                # ships of the input lines already under way at T0.
                # 'full': W lines filled over the whole box, A lines upstream of the crossing;  'up': only upstream of the first crossing
                stop = {'A0': 25, 'A1': 25, 'W0': -440, 'W1': -440, 'W2': -440}
                for k in stop:
                    d = INP[k][0]; i = [abs(v) for v in d].index(1); s = -((self.ent[k] - T0) // 48) - 1
                    s = -(-(T0 - self.ent[k]) // 48) - 1   # first slot already past the entry point
                    cnt = 0
                    while True:
                        u = unpack(ship_at(INP[k], s, T0))
                        if (u[:, i] < lo[i] if d[i] < 0 else u[:, i] > hi[i]).any(): break
                        if u[:, i].min() < stop[k] and (fill == 'up' or k[0] == 'A'): break
                        self.w.add(pack(u)); cnt += 1; s -= 1
                    self.prefilled[k] = cnt
        else:
            self.w = World(snap[0], snap[1], lo, hi)
        self.skip = {k: set() for k in INP}; self.tslots = set(); self.injected = 0
    def run_to(self, T1):
        w = self.w
        while w.T < T1:
            nx = min(T1, (w.T // 12 + 1) * 12); due = []
            for k, e in self.ent.items():
                s = -((e - w.T) // 48)            # first slot with e+48 s >= now
                s = -(-(w.T - e) // 48)
                T = e + 48 * s
                if T < nx: due.append((T, k, s))
            for T, k, s in sorted(due):
                if T > w.T: w.advance(T - w.T)
                if (s in self.tslots) if k == 'T' else (s not in self.skip[k]):
                    w.add(ship_at(INP[k], s, T)); self.injected += 1
            if nx > w.T: w.advance(nx - w.T)
            if w.T % 12 == 0: w.purge()
    def state(self): return np.sort(self.w.c)

if __name__ == '__main__':
    n = int(sys.argv[1]); var = sys.argv[2] if len(sys.argv) > 2 else ''
    kw = dict(lo=[-600, -500, -2800], hi=[400, 330, 620], depth=60) if 'big' in var else {}
    kw['fill'] = 'up' if 'up' in var else 'none' if 'none' in var else 'full'
    if kw['fill'] == 'none': kw['fill'] = None
    f = open(f'quiet_{n}{var}.log', 'w'); t = time.time()
    c = Counter(n, **kw); prev = c.state(); same = 0
    T = -(-T0 // 48) * 48
    c.run_to(T); print('fill', kw['fill'], c.w.lo, c.w.hi, 'prefilled', c.prefilled, 'T0', T0, 'first', T, 'entry', c.ent, file=f, flush=True)
    since = None
    while T < 12000:
        T += 48; c.run_to(T); s = c.state()
        eq = np.array_equal(s, prev); prev = s
        if eq and since is None: since = T - 48
        if not eq: since = None
        if T % 480 == 0 or eq: print(T, len(s), eq, 'out', len(c.w.out), 'strange', c.w.strange, round(time.time() - t, 1), file=f, flush=True)
        if since is not None and T - since >= 480: break
    b = set(block(n).tolist())
    print('steady since', since, 'cells', len(prev), 'block present', b <= set(prev.tolist()), file=f, flush=True)
    np.savez(f'quiet_{n}{var}.npz', c=prev, T=T, since=-10**9 if since is None else since)
    json.dump([(a, b_) for a, b_ in c.w.out], open(f'quiet_{n}{var}_out.json', 'w'))
