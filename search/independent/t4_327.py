"""kind 327: single slots and small patterns, followed for a long time"""
from t3_kinds import *
k = SPEC['kinds'][327]; assert k['id'] == 327
K, V = k['killer'], k['victim']; C, TK, TV = geometry(K, V)
for name, seq in [('K only', [(1, 0)]), ('V only', [(0, 1)]), ('K+V', [(1, 1)])]:
    w = World(np.zeros(0, np.int64), int(min(TK, TV)) - 100, C - 95, C + 95)
    w.add(ship_at(K, 0, w.T)) if seq[0][0] else None
    w.add(ship_at(V, 0, w.T)) if seq[0][1] else None
    T0 = w.T
    pops = []
    while w.T < T0 + 3000:
        w.advance(12); w.purge() if w.T % 12 == 0 or True else None
        pops.append(len(w.c))
        if not len(w.c): break
    a = unpack(w.c)
    print(name, 'end', w.T - T0, 'left', len(w.c), 'box', (a.min(0).tolist(), a.max(0).tolist()) if len(a) else None)
    print('  exits', [(('K' if i == line_id(K, 0) else 'V' if i == line_id(V, 0) else 'other'), i) for _, i in w.out])
    print('  pop', pops[::4][:60])
    if len(a):
        c = np.sort(w.c); p = next((i for i in range(1, 61) if np.array_equal(np.sort(step(c, i)), c)), None); print('  period', p)
print('--- short patterns')
import itertools
def trial(seq, cap=900):
    n = len(seq); w = World(np.zeros(0, np.int64), int(min(TK, TV)) - 100, C - 95, C + 95); T0 = w.T
    exp = {line_id(K, s) for s, (a, b) in enumerate(seq) if a} | {line_id(V, s) for s, (a, b) in enumerate(seq) if b and not a}
    while w.T < T0 + 48 * n + cap:
        if (w.T - T0) % 48 == 0 and (w.T - T0) // 48 < n:
            s = (w.T - T0) // 48
            for f, L in zip(seq[s], (K, V)):
                if f: w.add(ship_at(L, s, w.T))
        w.advance(12); w.purge()
        if not len(w.c) and (w.T - T0) >= 48 * n: break
    got = {i for _, i in w.out}
    return got == exp and not len(w.c), len(w.c), len(exp - got), len(got - exp)
for n in (1, 2, 3):
    for word in itertools.product(((0, 0), (0, 1), (1, 0), (1, 1)), repeat=n):
        try: r = trial(word)
        except AssertionError as e: r = (False, str(e))
        if not r[0]: print(''.join('.VKB'[2 * a + b] for a, b in word), r)
