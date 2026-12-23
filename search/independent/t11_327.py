"""kind 327, minimal failing word: V in slot 0, K in slot 1 (no other ships). No box, no purge, slow version too."""
from t3_kinds import *
k = SPEC['kinds'][327]; K, V = k['killer'], k['victim']; C, TK, TV = geometry(K, V); print('C', C, 'TK', TK, 'TV', TV)
Ts = -60
c = np.concatenate([ship_at(V, 0, Ts), ship_at(K, 1, Ts)])
ideal = lambda T: np.sort(np.concatenate([ship_at(V, 0, T), ship_at(K, 1, T)]))
first = None; md = None
for T in range(Ts, 301):
    if not np.array_equal(np.sort(c), ideal(T)) and first is None: first = T
    if T == 300: break
    c = step(c)
s = np.array(sorted(slow_dict(unpack(np.concatenate([ship_at(V, 0, Ts), ship_at(K, 1, Ts)])).tolist(), 300 - Ts)))
print('slow == fast', np.array_equal(np.sort(pack(s)), np.sort(c)), 'first deviation from two ideal ships at T', first)
u = unpack(c); got = []
for r in (9,):
    for g in components(u, r): print(len(g), u[g].min(0), u[g].max(0), recog(u[g], 300))
print('V0', line_id(V, 0), 'K1', line_id(K, 1))
# where does the assertion of the de Bruijn run fire
seq = debruijn(4, 4); seq = [(x >> 1, x & 1) for x in seq + seq[:3]]
import t3_kinds, ca
_a = World.add
def add(self, keys):
    try: _a(self, keys)
    except AssertionError: print('too close at T', self.T, 'cells', len(self.c), 'C', C, unpack(self.c).min(0), unpack(self.c).max(0)); raise
World.add = add
try: run_kind(K, V, seq)
except AssertionError: print('assert')
print('seq start', ''.join('.VKB'[2 * a + b] for a, b in seq[:40]))
