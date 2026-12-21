"""3,6/5：+z の列の級を +3・+9・+12・+4 ずらす直角の衝突を、水平の 4 つの向きについて、列どうしの差として一覧にする。
+4 は逆向きに 1 隻出るので、同じ線を k 枠あとに来る宇宙船（いけにえ）との正面衝突で両方が消える k も調べる。
usage: python -X utf8 logic36_shiftlib.py DIR"""
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

from logic36 import P, Z, key, orients, unkey
from logic36_circuit import SH, V
from logic36_machine import fast

OR = orients()


def mapl(m, l):
    """線 [向き, τ, q] を m で回す（宇宙船の置き方の基準のずれも直す）"""
    d, t, q = l[0], l[1], V(*l[2]); d2 = tuple(int(v) for v in m @ V(*d)); f = (SH[tuple(d)].at(0) + q) @ m.T; return d2, int(t), f.min(0) - SH[d2].at(0).min(0)


def lib(o):
    out = {}
    for r in json.load(open(os.path.join(o, "react4_perp_00.json"))):
        c, ships, still, own = r
        if still or len(ships) > 2 or any(s[3] for s in ships):
            continue
        for me, ot in ((own[1], own[0]), (own[0], own[1])):                   # me = ずらされる側、ot = 消える側
            ax = [abs(v) for v in me[0]].index(1); lat = [v for v in range(3) if v != ax]
            if any([s[2][v] for v in lat] != [me[2][v] for v in lat] or abs(s[0][ax]) != 1 for s in ships):
                continue
            f = [s for s in ships if s[0] == me[0]]; b = [s for s in ships if s[0] != me[0]]
            if len(f) != 1:
                continue
            for m in OR:
                if tuple(m @ V(*me[0])) != Z:
                    continue
                M, O, F = mapl(m, me), mapl(m, ot), mapl(m, f[0]); d = int(F[2][2] - M[2][2]) % 15
                if d == 0 or (b and d != 4):
                    continue
                k = (O[0], O[1] - M[1], *(O[2] - M[2]).tolist()); v = (F[1] - M[1], *(F[2] - M[2]).tolist()); u = None
                if b:
                    B = mapl(m, b[0]); u = (B[1] - M[1], *(B[2] - M[2]).tolist())
                j = k[1:]; s = int(np.dot(j[1:], O[0])) // 15; k = (k[0], j[0] - P * s, *(np.array(j[1:]) - 15 * s * V(*O[0])).tolist())
                out.setdefault(d, {})[k] = (v, u)
    return out


def meet(a):
    """+4：枠 0 を当て、枠 k の宇宙船を置いて、ずれた枠 0 だけが残るか"""
    k, v, u, n = a; d = k[0]; T0 = -120; c = [SH[Z].at(T0)]                        # Z の列 τ=0, q=0
    c.append(SH[d].at(T0 - k[1]) + V(*k[2:])); c += [SH[Z].at(T0 - 48 * n)] if n else []; T = 560; e = {tuple(x) for x in unkey(fast(key(np.concatenate(c)), T - T0)).tolist()}; w = SH[Z].at(T - v[0]) + V(*v[1:])
    if not n:
        w = np.concatenate([w, SH[(0, 0, -1)].at(T - u[0]) + V(*u[1:])])
    return a, e == {tuple(x) for x in w.tolist()}


if __name__ == "__main__":
    o = sys.argv[1]; L = lib(o); print({d: len(v) for d, v in L.items()}); J = [(k, v, u, n) for k, (v, u) in L[4].items() for n in range(0, 11)]
    with Pool(6) as p:
        R = p.map(meet, J)
    ok = {}
    for (k, v, u, n), g in R:
        ok.setdefault(n, []).append(g)
    print("+4 の、k 枠あとの宇宙船で逆向きが消える組の数", {n: f"{sum(g)}/{len(g)}" for n, g in ok.items()})
    json.dump({str(d): [[list(k[0]), *k[1:], v, u] for k, (v, u) in t.items()] for d, t in L.items()}, open(os.path.join(o, "shiftlib.json"), "w"))
    for d in L:
        print(d, {(v[0], v[3]) for v, _ in L[d].values()})
