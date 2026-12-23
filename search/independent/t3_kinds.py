"""Collisions: stream of slots with (K,V) presence following a de Bruijn sequence over 4 letters.
usage: t3_kinds.py part nparts outfile [order]"""
import sys, time
from ca import *

def debruijn(k, n):
    a = [0] * k * n; seq = []
    def db(t, p):
        if t > n:
            if n % p == 0: seq.extend(a[1:p + 1])
        else:
            a[t] = a[t - p]; db(t + 1, p)
            for j in range(a[t - p] + 1, k): a[t] = j; db(t + 1, t)
    db(1, 1); return seq

U = {d: [unpack(SHIP[d][p]) for p in range(20)] for d in SHIP}
CEN = {d: np.mean([(u.min(0) + u.max(0)) / 2 - 0.75 * p * np.array(d) for p, u in enumerate(U[d])], axis=0) for d in U}
TUBE = {d: (np.min([u.min(0) for u in U[d]], axis=0), np.max([u.max(0) for u in U[d]], axis=0)) for d in U}

@nb.njit(cache=True)
def near2(a, b):
    """any pair with Chebyshev distance <= 2"""
    for i in range(len(a)):
        for j in range(len(b)):
            if abs(a[i,0]-b[j,0]) <= 2 and abs(a[i,1]-b[j,1]) <= 2 and abs(a[i,2]-b[j,2]) <= 2: return True
    return False

@nb.njit(cache=True)
def member(sortedA, q):
    out = np.zeros(len(q), np.bool_)
    ix = np.searchsorted(sortedA, q)
    for i in range(len(q)): out[i] = ix[i] < len(sortedA) and sortedA[ix[i]] == q[i]
    return out

def geometry(K, V):
    dk, dv = np.array(K[0]), np.array(V[0])
    ik, iv = int(np.argmax(abs(dk))), int(np.argmax(abs(dv)))
    assert ik != iv
    ck = CEN[tuple(K[0])] + K[2]; cv = CEN[tuple(V[0])] + V[2]
    C = np.zeros(3)
    C[ik] = cv[ik]; C[iv] = ck[iv]; io = 3 - ik - iv; C[io] = (ck[io] + cv[io]) / 2
    TK = K[1] + (C[ik] - ck[ik]) * dk[ik] / 0.75; TV = V[1] + (C[iv] - cv[iv]) * dv[iv] / 0.75
    return np.round(C).astype(int), TK, TV

def run_kind(K, V, seq, box=95, lead=88):
    """seq: list of (k,v).  returns dict of results"""
    C, TK, TV = geometry(K, V)
    n = len(seq); inK, inV = int(round(TK)) - lead, int(round(TV)) - lead
    start = min(inK, inV) // 12 * 12
    end = 48 * n + int(max(TK, TV)) + 500
    w = World(np.zeros(0, np.int64), start, C - box, C + box)
    ev = {}
    for s, (k, v) in enumerate(seq):
        if k: ev.setdefault(inK + 48 * s, []).append((K, s))
        if v: ev.setdefault(inV + 48 * s, []).append((V, s))
    expect = {line_id(K, s) for s, (k, v) in enumerate(seq) if k} | {line_id(V, s) for s, (k, v) in enumerate(seq) if v and not k}
    tk0, tk1 = TUBE[tuple(K[0])]; tv0, tv1 = TUBE[tuple(V[0])]
    ik = int(np.argmax(np.abs(K[0]))); iv = int(np.argmax(np.abs(V[0])))
    ka = [i for i in range(3) if i != ik]; va = [i for i in range(3) if i != iv]
    olo = np.full(3, 10**9); ohi = -olo; dlo = olo.copy(); dhi = ohi.copy()
    dirty = np.zeros(48, bool); kbroken = 0
    contact = set()          # (T mod 48 , T div 48, line, slot) made relative later
    vstat = {}               # (phase, slot offset, k_s) -> set of status
    longest = cur = 0
    active = lambda inn, T: range(max(0, (T - inn - 260) // 48), (T - inn) // 48 + 1)
    for T in range(start, end):
        for (L, s) in ev.pop(T, []): w.add(ship_at(L, s, T))
        if T % 12 == 0: w.purge()
        if len(w.c) == 0 and not ev: break
        A = np.sort(w.c)
        outs = {i for _, i in w.out[-60:]}
        rest = np.ones(len(A), bool); D = []
        for s in active(inK, T):
            if s < n and seq[s][0] and line_id(K, s) not in outs:
                c = ship_at(K, s, T); m = member(A, c)
                if not m.all():
                    kbroken += 1; D.append(c[~m])
                rest[np.searchsorted(A, c[m])] = False
        for s in active(inV, T):
            if s < n and seq[s][1] and line_id(V, s) not in outs:
                c = ship_at(V, s, T); m = member(A, c); ok = bool(m.all())
                if ok: rest[np.searchsorted(A, c)] = False
                vstat.setdefault((T % 48, T // 48 - s, seq[s][0]), set()).add(ok)
        if rest.any(): D.append(A[rest])
        if D:
            D = unpack(np.concatenate(D)); dirty[T % 48] = True; cur += 1; longest = max(longest, cur)
            dlo = np.minimum(dlo, D.min(0)); dhi = np.maximum(dhi, D.max(0))
            for name, L in (('K', K), ('V', V)):
                base = (T - L[1]) // 48
                for s in range(base - 5, base + 7):
                    if near2(D, U_at(L, s, T)): contact.add((T % 48, T // 48 - s, name))
        else: cur = 0
        a = unpack(A)
        ink = np.ones(len(a), bool); inv = np.ones(len(a), bool)
        for i in ka: ink &= (a[:, i] >= tk0[i] + K[2][i]) & (a[:, i] <= tk1[i] + K[2][i])
        for i in va: inv &= (a[:, i] >= tv0[i] + V[2][i]) & (a[:, i] <= tv1[i] + V[2][i])
        o = a[~(ink | inv)]
        if len(o): olo = np.minimum(olo, o.min(0)); ohi = np.maximum(ohi, o.max(0))
        w.advance(1)
    left = len(w.c); got = [i for _, i in w.out]
    # ideal-ideal contacts (static)
    for T in range(48):
        ks = range((T - K[1]) // 48 - 6, (T - K[1]) // 48 + 8); vs = range((T - V[1]) // 48 - 6, (T - V[1]) // 48 + 8)
        for s in ks:
            for r in vs:
                if near2(U_at(K, s, T), U_at(V, r, T)): contact |= {(T, -s, 'K'), (T, -r, 'V')}
    # memoryless clean phase and the range of slots that matter between clean phases
    best = None
    for f in range(48):
        if dirty[f]: continue
        if any(len(v) > 1 for (p, _, _), v in vstat.items() if p == f): continue
        off = [o + (0 if p >= f else -1) for p, o, _ in contact]   # window index - slot
        sp = (max(off) - min(off) + 1) if off else 0
        if best is None or sp < best[1]: best = (f, sp)
    return dict(ok=left == 0 and len(got) == len(set(got)) and set(got) == expect, left=left, missing=len(expect - set(got)), extra=len(set(got) - expect),
                C=C.tolist(), out_lo=olo.tolist(), out_hi=ohi.tolist(), D_lo=dlo.tolist(), D_hi=dhi.tolist(), kbroken=kbroken,
                clean_phases=int((~dirty).sum()), longest_dirty=longest, best=best, strange=w.strange, end=w.T, start=start, slots=n)

def U_at(L, s, T):
    k, r = divmod(T - L[1] - 48 * s, 20); d = tuple(L[0])
    return U[d][r] + (np.array(L[2]) + 15 * k * np.array(d))

if __name__ == '__main__':
    part, np_, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    order = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    seq = debruijn(4, order); seq = seq + seq[:order - 1]
    assert len({tuple(seq[i:i + order]) for i in range(len(seq) - order + 1)}) == 4 ** order
    seq = [(x >> 1, x & 1) for x in seq]
    ids = [int(x) for x in sys.argv[5].split(',')] if len(sys.argv) > 5 else None
    with open(out, 'a') as f:
        for i, k in enumerate(SPEC['kinds']):
            if (ids is None and i % np_ != part) or (ids is not None and k['id'] not in ids): continue
            t = time.time()
            try: r = run_kind(k['killer'], k['victim'], seq)
            except Exception as e: r = dict(ok=False, error=repr(e))
            r.update(id=k['id'], spec_ok=k['ok'], sec=round(time.time() - t, 1), order=order); f.write(json.dumps(r) + '\n'); f.flush()
