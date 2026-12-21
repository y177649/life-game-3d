"""9 マス離した 2 本の線に 3 本目（どの線とも 9 マス以上離す）を足し、同じ置き方から増やす・減らすの両方ができるかを調べる。
usage: python -X utf8 logic36_threelane.py DIR"""
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

import logic36_lanes as L


def job(ln):
    E = np.concatenate([L.edges(*l) for l in ln]); E = E[(E[:, 0] != E[:, 1]) | (E[:, 2] != 0)]
    ids, inv = np.unique(E[:, :2], return_inverse=True); inv = inv.reshape(-1, 2); n = len(ids)
    _, lab = connected_components(coo_matrix((np.ones(len(E), np.int32), (inv[:, 0], inv[:, 1])), (n, n)), connection="strong")
    ok = lab[inv[:, 0]] == lab[inv[:, 1]]; e, w = inv[ok], E[ok, 2]; got = {}
    for s in (1, -1):                                                   # 正（負）の閉路をもつ成分の番号
        u, v = np.unique(e, return_inverse=True); v = v.reshape(-1, 2); d = np.zeros(len(u), np.int64); hit = np.zeros(0, np.int64)
        for i in range(len(u) + 2):
            d2 = d.copy(); np.maximum.at(d2, v[:, 1], d[v[:, 0]] + s * w)
            if np.array_equal(d, d2):
                break
            if d2.max() > 6000 or i > len(u):
                hit = u[(d2 > d) | (d2 > 3000)]; break
            d = d2
        got[s] = set(lab[hit].tolist())
    b = got[1] & got[-1]
    return ln, len(got[1]), len(got[-1]), [int((lab == c).sum()) for c in b], sorted({int(ids[i]) // (L.W * L.W * 15) for i in np.nonzero(np.isin(lab, list(b)))[0]})[:6]


if __name__ == "__main__":
    o = sys.argv[1]; J = [((0, 0, 0), (9, 0, 0), (a, b, r)) for a in range(-13, 23) for b in range(0, 15) for r in range(3) if max(abs(a), abs(b)) >= 9 and max(abs(a - 9), abs(b)) >= 9]
    print(len(J), "通り", flush=True); out = []
    with Pool(10, L.init, (os.path.join(o, sys.argv[2] if len(sys.argv) > 2 else "morph.json"),)) as p:
        for r in p.imap_unordered(job, J):
            if r[3]:
                out.append(r); print("★", r, flush=True)
    print("両方できる", len(out)); json.dump(out, open(os.path.join(o, "threelane_" + (sys.argv[2] if len(sys.argv) > 2 else "morph.json")), "w"))
