"""3,6/5：+1 と −1 を同じ静物でするのに要る「級をずらす列」の本数を、少ない順に調べる。
銃の級は線ごとに 1 つ。ずらす列（+3, +9, +12, +4）はどの枠に当てるかを自由に選べるとすると、使える級 = 銃の級 + ずらし方の部分和。
usage: python -X utf8 logic36_minlines.py DIR 最大の本数 dx,dy [...]"""
import itertools
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

import logic36_lanes as L

KIND = (3, 9, 12, 4)


def scc(E):
    ids, inv = np.unique(E[:, :2], return_inverse=True); inv = inv.reshape(-1, 2)
    n, lab = connected_components(coo_matrix((np.ones(len(E), np.int32), (inv[:, 0], inv[:, 1])), (len(ids),) * 2), connection="strong"); ok = lab[inv[:, 0]] == lab[inv[:, 1]]
    return ok, lab[inv[:, 0]]


def cyc(E, s):
    """正（s=1）・負（s=-1）の閉路があるか（成分 1 つの辺だけを渡す）"""
    u, v = np.unique(E[:, :2], return_inverse=True); v = v.reshape(-1, 2); d = np.zeros(len(u), np.int64); w = s * E[:, 2]
    for _ in range(len(u) + 2):
        d2 = d.copy(); np.maximum.at(d2, v[:, 1], d[v[:, 0]] + w)
        if np.array_equal(d, d2):
            return False
        d = d2
        if d.max() > 2000:
            return True
    return True


def both(E):
    if not len(E):
        return None
    ok, lab = scc(E); E, lab = E[ok], lab[ok]; out = []
    for c in np.unique(lab[E[:, 2] > 0]) if len(E) else []:
        e = E[lab == c]
        if (e[:, 2] < 0).any() and cyc(e, 1) and cyc(e, -1):
            out.append((len(np.unique(e[:, 0])), e))
    return out


def sums(h):
    return sorted({sum(c) % 15 for k in range(len(h) + 1) for c in itertools.combinations(h, k)})


def job(a):
    o, (dx, dy), mx = a; L.init(os.path.join(o, "morph.json"))
    E = np.unique(np.concatenate([np.c_[L.edges(dx * l, dy * l, r), np.full(len(L.H) * 5, l)] for l in (0, 1) for r in range(3)]), axis=0); E = E[(E[:, 0] != E[:, 1]) | (E[:, 2] != 0)]
    B = both(E)
    if not B:
        return (dx, dy), None, []
    E = np.concatenate([e for _, e in B]); hs = [h for k in range(mx + 1) for h in itertools.combinations_with_replacement(KIND, k)]; R = []; seen = {}
    P = sorted(((len(x) + len(y), x, y) for x in hs for y in hs if len(x) + len(y) <= mx), key=lambda v: (v[0], v[1].count(4) + v[2].count(4)))
    for n, x, y in P:
        if R and n > R[0][0]:
            break
        for g in range(15):
            ca, cb = sums(x), sorted((g + v) % 15 for v in sums(y)); k = (tuple(ca), tuple(cb))
            if k not in seen:
                m = np.isin(E[:, 3], ca) & (E[:, 4] == 0) | np.isin(E[:, 3], cb) & (E[:, 4] == 1); r = both(E[m]); seen[k] = sum(v[0] for v in r) if r else 0
            if seen[k]:
                R.append((n, x, y, g, seen[k]))
    return (dx, dy), len(E), R


if __name__ == "__main__":
    o, mx = sys.argv[1], int(sys.argv[2]); J = [(o, tuple(map(int, v.split(","))), mx) for v in sys.argv[3:]]; out = []
    with Pool(int(os.environ.get("NP", 6))) as p:
        for d, n, R in p.imap_unordered(job, J):
            out.append([d, n, R]); print(d, "全部の級で", n, "最少の本数", R[0][0] if R else None, len(R), R[:6], flush=True)
    json.dump(out, open(os.path.join(o, "minlines.json"), "w"))
