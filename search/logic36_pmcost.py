"""3,6/5：+1・−1 の当て方を、銃の列から作る手間が小さい順に探す。手間 = 隻数 + 4 ×（余りを変える回数）。
線 l の銃の級の余りを n_l とし、級 c の宇宙船は (c - n_l) mod 3 回だけ +4 の衝突が要るとする。usage: python -X utf8 logic36_pmcost.py DIR DX DY [秒]"""
import collections
import heapq
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

import logic36_lanes as L
from logic36_pm import check

O = SH_ = None


def init(o, dx, dy):
    global O, SH_
    f = os.path.join(o, "morph.json"); L.init(f); SH_ = json.load(open(f))["shapes"]; E = np.concatenate([np.c_[L.edges(dx * l, dy * l, r), np.full(len(L.H) * 5, l)] for l in (0, 1) for r in range(3)]); E = E[(E[:, 0] != E[:, 1]) | (E[:, 2] != 0)]
    ids, inv = np.unique(E[:, :2], return_inverse=True); inv = inv.reshape(-1, 2); _, lab = connected_components(coo_matrix((np.ones(len(E), np.int32), (inv[:, 0], inv[:, 1])), (len(ids),) * 2), connection="strong"); E = E[lab[inv[:, 0]] == lab[inv[:, 1]]]; O = collections.defaultdict(list)
    for a, b, mz, c, l in np.unique(E, axis=0).tolist():
        O[a].append((b, mz, l, c))


def job(a):
    s0, n0, n1 = a; n = (n0, n1); D = {(s0, 0): 0}; par = {}; h = [(0, s0, 0)]; got = {}; t0 = time.time()
    while h and len(got) < 2 and time.time() - t0 < 60:
        d, s, z = heapq.heappop(h)
        if D[s, z] < d:
            continue
        if s == s0 and abs(z) == 15 and z not in got:
            w, m = [], (s, z)
            while m != (s0, 0):
                m, x = par[m]; w.append(x)
            got[z] = (d, w[::-1])
        for b, mz, l, c in O[s]:
            q = z + mz; e = d + 1 + 4 * ((c - n[l]) % 3)
            if abs(q) <= 45 and e < D.get((b, q), 1 << 30) and e < 60:
                D[b, q] = e; par[b, q] = ((s, z), (l, c)); heapq.heappush(h, (e, b, q))
    return a, got


if __name__ == "__main__":
    o, dx, dy = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); lim = float(sys.argv[4]) if len(sys.argv) > 4 else 1800; init(o, dx, dy); W = L.W; S = list(O); rng = np.random.default_rng(0); t0 = time.time(); R = []; n = 0
    J = [(s, a, b) for s in rng.permutation(S).tolist() if len(SH_[s // (W * W * 15)]) == 4 for a in range(3) for b in range(3)]; best = 1 << 30
    with Pool(10, init, (o, dx, dy)) as p:
        for (s, a, b), g in p.imap_unordered(job, J):
            n += 1
            if len(g) == 2 and g[15][0] + g[-15][0] < best:
                st = [s // (W * W * 15), s // (W * 15) % W - 40, s // 15 % W - 40, s % 15]
                if all(check(SH_, st, g[q][1], q, dx, dy, 48) for q in g):
                    best = g[15][0] + g[-15][0]; R.append(dict(state=st, block=(np.array(SH_[st[0]]) + st[1:]).tolist(), lane2=[dx, dy], n=[a, b], cost=best, **{"+": g[15][1], "-": g[-15][1]})); json.dump(R, open(os.path.join(o, f"pmcost_{dx}_{dy}.json"), "w")); print(best, st, (a, b), "+", g[15], "-", g[-15], flush=True)
            if time.time() - t0 > lim:
                p.terminate(); break
    print("調べた", n, "/", len(J))
