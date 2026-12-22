"""3D CA (S3,6 / B5, 26 neighbours). Independent implementation.
Cells = int64 keys: ((x+O)<<42)|((y+O)<<21)|(z+O).  Hash-table step (unbounded for |coord|<2^20)."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import gzip, json, itertools
import numpy as np, numba as nb
O = 1 << 20
MASK = (1 << 21) - 1
HERE = os.path.dirname(os.path.abspath(__file__))
SPEC = json.load(gzip.open(os.path.join(HERE, '..', 'runs', 'logic_3-6-5_spec.json.gz'), 'rt', encoding='utf8'))

def pack(a):
    a = np.asarray(a, dtype=np.int64).reshape(-1, 3)
    return ((a[:, 0] + O) << 42) | ((a[:, 1] + O) << 21) | (a[:, 2] + O)

def unpack(k):
    k = np.asarray(k, dtype=np.int64)
    return np.stack([(k >> 42) - O, ((k >> 21) & MASK) - O, (k & MASK) - O], axis=1)

def dpack(v):
    """key offset of a translation (additive as long as coords stay in range)"""
    return (int(v[0]) << 42) + (int(v[1]) << 21) + int(v[2])

NB = np.array([dpack(v) for v in itertools.product((-1, 0, 1), repeat=3) if v != (0, 0, 0)], dtype=np.int64)

@nb.njit(cache=True)
def _run(cells, steps, nbr):
    cur = cells.copy()
    size = 1024
    while size < 60 * len(cur) + 64: size *= 2
    # table is grown when the touched count passes half
    tk = np.zeros(size, np.int64); tv = np.zeros(size, np.uint8)
    used = np.empty(size, np.int64)
    for _ in range(steps):
        while True:
            m = size - 1; nu = 0; full = False
            for i in range(len(cur)):
                c = cur[i]
                for j in range(27):
                    if j == 26: k = c; add = 64
                    else: k = c + nbr[j]; add = 1
                    h = k * -7046029254386353131
                    h = (h ^ (h >> 32)) & m
                    while tv[h] != 0 and tk[h] != k: h = (h + 1) & m
                    if tv[h] == 0:
                        tk[h] = k; used[nu] = h; nu += 1
                    tv[h] += np.uint8(add)
                if nu * 2 > size: full = True; break
            if not full: break
            size *= 4
            tk = np.zeros(size, np.int64); tv = np.zeros(size, np.uint8); used = np.empty(size, np.int64)
        cnt = 0
        for a in range(nu):
            v = tv[used[a]]
            n = v & 63
            if (v >= 64 and (n == 3 or n == 6)) or (v < 64 and n == 5):
                used[cnt] = used[a]; cnt += 1
                tv[used[cnt-1]] = 255   # mark alive, cleared below
            else:
                tv[used[a]] = 254       # cleared below; cannot be reached via `used` prefix
        new = np.empty(cnt, np.int64)
        for a in range(cnt): new[a] = tk[used[a]]
        # full clear when cheap, otherwise re-probe
        tv[:] = 0
        cur = new
    return cur

def step(cells, n=1):
    return _run(np.asarray(cells, np.int64), n, NB)

def slow_dense(cells_xyz, n):
    """independent slow version: dense uint8 array, sum of 26 shifted copies"""
    a = np.asarray(cells_xyz).reshape(-1, 3)
    if len(a) == 0: return a
    lo = a.min(0) - n - 2; hi = a.max(0) + n + 3
    g = np.zeros(hi - lo, np.uint8); g[tuple((a - lo).T)] = 1
    for _ in range(n):
        s = np.zeros_like(g)
        for v in itertools.product((-1, 0, 1), repeat=3):
            if v == (0, 0, 0): continue
            s += np.roll(g, v, axis=(0, 1, 2))
        g = np.where(g == 1, (s == 3) | (s == 6), s == 5).astype(np.uint8)
    return np.argwhere(g) + lo

def slow_dict(cells_xyz, n):
    """third version: python sets"""
    cur = {tuple(int(v) for v in c) for c in cells_xyz}
    offs = [v for v in itertools.product((-1, 0, 1), repeat=3) if any(v)]
    for _ in range(n):
        cnt = {}
        for c in cur:
            for o in offs:
                k = (c[0]+o[0], c[1]+o[1], c[2]+o[2]); cnt[k] = cnt.get(k, 0) + 1
        cur = {k for k, c in cnt.items() if (c == 5 and k not in cur) or (c in (3, 6) and k in cur)}
    return cur

# ---------- ships ----------
SHIP = {}      # d -> list of 20 key arrays (phase 0..19)
for s in SPEC['ship']:
    d = tuple(s['d']); c = pack(s['cells']); ph = []
    for p in range(20):
        ph.append(np.sort(c)); c = step(c)
    SHIP[d] = ph

def ship_at(line, s, T):
    """keys of the ship of slot s of line [d,t,q] at time T"""
    d, t, q = line; d = tuple(d)
    p = T - t - 48 * s
    k, r = divmod(p, 20)
    return SHIP[d][r] + dpack([q[i] + 15 * k * d[i] for i in range(3)])

# recognition of ships in any of the 48 orientations
def _norm(xyz):
    lo = xyz.min(0); z = xyz - lo
    return np.sort(pack(z)).tobytes(), lo
RECOG = {}
def _build():
    for d0, name in [(tuple(s['d']), s['d']) for s in SPEC['ship']]:
        for p in range(20):
            key, lo = _norm(unpack(SHIP[d0][p]))
            assert key not in RECOG
            RECOG[key] = ('std', d0, p, lo)
    base = SHIP[(1, 0, 0)]
    for perm in itertools.permutations(range(3)):
        for sg in itertools.product((1, -1), repeat=3):
            dv = [0, 0, 0]; dv[perm.index(0)] = sg[perm.index(0)]
            for p in range(20):
                a = unpack(base[p])[:, perm] * np.array(sg)
                key, lo = _norm(a)
                if key not in RECOG: RECOG[key] = (f'perm{perm}sg{sg}', tuple(dv), p, lo)
_build()

def canon(kind, d, Q, T0):
    """ship whose phase 0 sits at offset Q at time T0 -> unique id"""
    i = [abs(v) for v in d].index(1)
    a = Q[i] * d[i]; k, r = divmod(a, 15)
    Q = list(Q); Q[i] = r * d[i]
    return (kind, tuple(d), tuple(int(v) for v in Q), int(T0 - 20 * k))

def line_id(line, s):
    d, t, q = line
    return canon('std', tuple(d), list(q), t + 48 * s)

def recog(xyz, T):
    key, lo = _norm(xyz)
    r = RECOG.get(key)
    if r is None: return None
    kind, d, p, lo0 = r
    return canon(kind, d, [int(v) for v in lo - lo0], T - p)

def components(xyz, r=2):
    """split into groups with Chebyshev distance >= r+1 between groups"""
    from scipy.spatial import cKDTree
    from scipy.sparse.csgraph import connected_components
    from scipy.sparse import coo_matrix
    n = len(xyz)
    if n == 0: return []
    pr = cKDTree(xyz).query_pairs(r + 0.1, p=np.inf, output_type='ndarray')
    m = coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(n, n)) if len(pr) else coo_matrix((n, n))
    k, lab = connected_components(m, directed=False)
    o = np.argsort(lab, kind='stable'); return np.split(o, np.cumsum(np.bincount(lab))[:-1])

class World:
    """Unbounded simulation. Ships that have left the box are removed only after being
    recognised cell by cell as an ideal ship, wholly past face d, moving outwards along d,
    with every other cell at Chebyshev distance >= 3. Logged in self.out as (T, id)."""
    def __init__(self, cells, T, lo, hi, every=12):
        self.c = np.asarray(cells, np.int64); self.T = T
        self.lo = np.array(lo); self.hi = np.array(hi)
        self.out = []; self.every = every; self.strange = 0
    def add(self, keys):
        """insert a ship; must be >=3 from everything present"""
        if len(self.c):
            a = unpack(self.c); b = unpack(keys)
            l = b.min(0) - 2; h = b.max(0) + 2
            assert not ((a >= l) & (a <= h)).all(1).any(), 'injection too close'
        self.c = np.concatenate([self.c, keys])
    def purge(self):
        xyz = unpack(self.c)
        o = ((xyz < self.lo) | (xyz > self.hi)).any(1)
        if not o.any(): return
        # take every cell within 40 of being outside, so that clusters are whole
        near = np.nonzero(((xyz < self.lo + 40) | (xyz > self.hi - 40)).any(1))[0]
        keep = np.ones(len(xyz), bool)
        left = near
        for r_ in (2, 4, 6, 9):          # a ship may consist of several pieces; widen the grouping
            if len(left) == 0: break
            rem = []
            for g in components(xyz[left], r_):
                idx = left[g]; a = xyz[idx]
                if not o[idx].all(): continue
                r = recog(a, self.T)
                if r is None: rem.append(idx); continue
                d = r[1]; i = [abs(v) for v in d].index(1)
                if (a[:, i] > self.hi[i]).all() if d[i] > 0 else (a[:, i] < self.lo[i]).all():
                    keep[idx] = False; self.out.append((self.T, r))
                else: rem.append(idx)
            left = np.concatenate(rem) if rem else np.zeros(0, np.int64)
        self.strange += len(left) > 0
        self.c = self.c[keep]
    def advance(self, n):
        self.c = step(self.c, n); self.T += n
