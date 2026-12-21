"""3,6/5：「増やす」当て方と同じ線だけで、下向きの宇宙船が返る反応（こだま。静物が動く・形が変わるものも含む）が起こせるかを調べる。
できれば、2 つの静物の高さの差で数を表し、両方を 1 ずつ上げながら返る時刻を比べて 0 を判定できる（上には銃が要らず、上限がない）。
同じ強連結成分の中に「増える閉路」と「こだま」があるものを数える。usage: python -X utf8 logic36_selfecho.py DIR [3 = 3 本目の線も足す]"""
import collections
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

import logic36_lanes as L

DN = None


def init(o):
    global DN
    L.init(os.path.join(o, "morph_echo.json")); e = np.array(json.load(open(os.path.join(o, "echo.json"))), np.int64); DN = e[e[:, 9] == 1, :8]


def job(ln):
    def E_(H, tag):
        L.H = H; return np.concatenate([np.c_[L.edges(*l), np.full(len(H) * 5, i), np.full(len(H) * 5, tag)] for i, l in enumerate(ln)])
    full = L.H; E = np.concatenate([E_(full, 0), E_(DN, 1)]); L.H = full
    E = E[(E[:, 0] != E[:, 1]) | (E[:, 2] != 0) | (E[:, 5] == 1)]
    ids, inv = np.unique(E[:, :2], return_inverse=True); inv = inv.reshape(-1, 2); n = len(ids)
    _, lab = connected_components(coo_matrix((np.ones(len(E), np.int32), (inv[:, 0], inv[:, 1])), (n, n)), connection="strong")
    ok = lab[inv[:, 0]] == lab[inv[:, 1]]; e, w, tag = inv[ok], E[ok, 2], E[ok, 5]; got = {}
    for s in (1, -1):
        u, v = np.unique(e, return_inverse=True); v = v.reshape(-1, 2); d = np.zeros(len(u), np.int64); hit = np.zeros(0, np.int64)
        for i in range(len(u) + 2):
            d2 = d.copy(); np.maximum.at(d2, v[:, 1], d[v[:, 0]] + s * w)
            if np.array_equal(d, d2):
                break
            if d2.max() > 6000 or i > len(u):
                hit = u[(d2 > d) | (d2 > 3000)]; break
            d = d2
        got[s] = set(lab[hit].tolist())
    ec = set(lab[e[tag == 1][:, 0]].tolist())
    return ln, bool(got[1]), bool(got[-1]), len(ec), [int((lab == c).sum()) for c in got[1] & ec], [int((lab == c).sum()) for c in got[-1] & ec]


if __name__ == "__main__":
    o = sys.argv[1]; J = [((0, 0, 0),)] + [((0, 0, 0), (a, b, r)) for a in range(9, 20) for b in range(20) for r in range(3)]
    if len(sys.argv) > 2:
        J = [((0, 0, 0), (9, 0, 0), (a, b, r)) for a in range(-13, 23) for b in range(15) for r in range(3) if max(abs(a), abs(b)) >= 9 and max(abs(a - 9), abs(b)) >= 9]
    n = collections.Counter(); out = []
    with Pool(8, init, (o,)) as p:
        for r in p.imap_unordered(job, J):
            n[("増" if r[1] else "", "減" if r[2] else "", "こだま" if r[3] else "", "増とこだま" if r[4] else "", "減とこだま" if r[5] else "")] += 1
            if r[4]:
                out.append(r); print("★", r, flush=True) if len(out) < 12 else None
    print(len(J), "通り", dict(n)); json.dump(out, open(os.path.join(o, f"selfecho{len(sys.argv) - 1}.json"), "w"))
