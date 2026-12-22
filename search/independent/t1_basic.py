import numpy as np, time
from ca import *
rng = np.random.default_rng(12345)
bad = tot = nonempty = 0
for trial in range(400):
    L = int(rng.integers(5, 15)); dens = rng.uniform(0.03, 0.5); n = int(rng.integers(1, 9))
    a = np.argwhere(rng.random((L, L, L)) < dens) + rng.integers(-3000, 3000, 3)
    if len(a) == 0: continue
    f = set(step(pack(a), n).tolist()); s = set(pack(slow_dense(a, n)).tolist())
    t = set(pack(np.array(sorted(slow_dict(a, n))).reshape(-1, 3)).tolist()) if trial < 80 else s
    tot += 1; bad += f != s or t != s; nonempty += len(s) > 0
print('random boards', tot, 'mismatch', bad, 'nonempty after', nonempty)
for s in SPEC['ship']:
    d = np.array(s['d']); a = np.array(s['cells']); k = pack(a)
    sizes = [len(step(k, i)) for i in range(20)]
    w = slow_dense(a, 20)
    ok = np.array_equal(np.sort(step(k, 20)), np.sort(pack(a + 15 * d)))
    ok2 = np.array_equal(np.sort(pack(w)), np.sort(pack(a + 15 * d)))
    sub = [i for i in range(1, 20) if len(step(k, i)) == len(a) and (lambda x, y: np.array_equal(x - x.min(0), y - y.min(0)))(unpack(np.sort(step(k, i))), unpack(np.sort(k)))]
    print('ship', d, len(a), 'box', a.min(0), a.max(0), 'fast', ok, 'slow', ok2, 'shorter period', sub, 'pop', sizes)
