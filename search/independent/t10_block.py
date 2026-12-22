"""is the block untouched at EVERY generation while 15 T ships pass (n=0,1,2) ?  how close do ships come? """
from t5_quiet import *
for n in (0, 1, 2):
    z = np.load(f'quiet_{n}.npz'); c = Counter(snap=(z['c'], int(z['T']))); w = c.w; T = w.T
    F = (T - c.ent['T']) // 48 + 1; c.tslots = set(range(F, F + 15)); b = block(n); B = unpack(b)
    lost = 0; near = 0; t1 = c.ent['T'] + 48 * (F + 15) + 1000; mind = 99
    while w.T < t1:
        c.run_to(w.T + 1); lost += not np.isin(b, w.c).all()
        u = unpack(w.c); u = u[((u >= [-10, -10, -10 + 15 * n]) & (u <= [15, 20, 15 + 15 * n])).all(1)]
        d = [np.abs(u - x).max(1) for x in B]; o = np.min(d, axis=0); o = o[~np.isin(pack(u), b)]
        if len(o): mind = min(mind, o.min())
    print('n', n, 'generations', t1 - T, 'with block incomplete', lost, 'min Chebyshev distance of any other cell', mind, flush=True)
