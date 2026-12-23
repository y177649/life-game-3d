"""usage: t6_op.py op n [fshift]   op: + - T Tgap ; starts from the quiet state of n"""
import sys, time, collections
from t5_quiet import *
op, n = sys.argv[1], int(sys.argv[2]); fs = int(sys.argv[3]) if len(sys.argv) > 3 else 0
name = {'+': 'plus', '-': 'minus'}.get(op, op) + f'_{n}' + (f'_F{fs}' if fs else '')
f = open(f'op_{name}.log', 'w'); t0 = time.time()
def P(*a): print(*a, file=f, flush=True)
z = np.load(f'quiet_{n}.npz'); q0 = z['c']; T = int(z['T'])
m = n + {'+': 1, '-': -1}.get(op, 0)
if m == n: q1 = q0
elif os.path.exists(f'quiet_{m}.npz'): q1 = np.load(f'quiet_{m}.npz')['c']; P('target = independently built quiet state', m)
else: q1 = None
b0, b1 = block(n), block(m)
assert set(b0.tolist()) <= set(q0.tolist())
calc = np.sort(np.concatenate([q0[~np.isin(q0, b0)], b1]))
P('quiet(n) with block moved == quiet(m):', None if q1 is None else np.array_equal(calc, q1)); q1 = calc
c = Counter(snap=(q0, T)); w = c.w
need = lambda k, j: (T - c.ent[k]) // 48 + 1 - j
if op in '+-':
    F = max(need(k, j) for k, js in PAT[op].items() for j in js) + fs
    for k, js in PAT[op].items(): c.skip[k] = {F + j for j in js}
    last = max(c.ent[k] + 48 * (F + j) for k, js in PAT[op].items() for j in js)
else:
    F = need('T', 0) + fs
    if op == 'T': c.tslots = set(range(F, F + 15))
    else:
        r = np.random.default_rng(7); c.tslots = {F + i for i in range(60) if r.random() < .5}
    last = c.ent['T'] + 48 * max(c.tslots)
P('start', T, 'F', F, 'time of slot F phase 0: 48F =', 48 * F, 'last hole/ship inserted at', last)
s1 = set(b1.tolist()); s0 = set(b0.tolist()); since = None; hist = []; maxd = 0; firstdiff = None; moved = []
while T < last + 9000:
    T += 48; c.run_to(T); s = c.state()
    d1 = len(np.setxor1d(s, q1, assume_unique=True)); d0 = len(np.setxor1d(s, q0, assume_unique=True))
    S = set(s.tolist()); pr = (s0 <= S, s1 <= S)
    if not moved or moved[-1][1] != pr: moved.append((T, pr)); P('T', T, 'block at old/new place', pr)
    if d0 and firstdiff is None: firstdiff = T
    maxd = max(maxd, d0)
    since = (T if since is None else since) if d1 == 0 and T > last else None
    if T % 480 == 0: P(T, 'cells', len(s), 'diff to old quiet', d0, 'to target', d1, 'exits', len(w.out), round(time.time() - t0, 1))
    if since is not None and T - since >= 480: break
ok = since is not None
# ships that left: compare with the periodic stream of the quiet state (exits recorded after `T start`)
qo = json.load(open(f'quiet_{n}_out.json')); Tq = int(z['T'])
per = {json.dumps([i[:3], i[3] % 48]) for t, i in qo if t > Tq - 480}
ids = {json.dumps(i): 1 for _, i in w.out}
lane = collections.defaultdict(set)
for _, i in w.out: lane[json.dumps([i[:3], i[3] % 48])].add(i[3] // 48)
tl = {json.dumps(line_id(INP['T'], s)): s for s in c.tslots}
tpass = [s for k, s in tl.items() if k in ids]
extra = {k: len(v) for k, v in lane.items() if k not in per}
tkey = json.dumps([line_id(INP['T'], 0)[:3], line_id(INP['T'], 0)[3] % 48]); 
holes = {k: max(lane[k]) - min(lane[k]) + 1 - len(lane[k]) if lane[k] else None for k in per}
P('RESULT', op, n, 'ok', ok, 'equal to target from T', since, 'first difference', firstdiff, 'max diff', maxd, 'end', w.T, 'strange', w.strange)
P('from 48F to equality:', None if not ok else since - 48 * F, 'from last insertion:', None if not ok else since - last)
P('T ships sent', len(c.tslots), 'passed exactly on line', len(tpass), 'extra lanes (not in quiet):', extra, 'is T lane', tkey in extra)
P('holes per quiet lane', holes)
P('block history', moved); P('sec', round(time.time() - t0, 1))
json.dump([(a, b) for a, b in w.out], open(f'op_{name}_out.json', 'w'))
