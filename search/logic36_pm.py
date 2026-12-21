"""3,6/5：横に DX,DY ずれた 2 本の線（15 の級すべて）だけで、同じ静物を +1 も −1 もする当て方を取り出し、宇宙船を置いて確かめる。
usage: python -X utf8 logic36_pm.py DIR DX DY [morph.json | morph_echo.json]"""
import collections
import json
import os
import sys

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

import logic36_lanes as L
from logic36 import Z, key, unkey
from logic36_circuit import SH
from logic36_machine import fast

GAP = 144


def place(sh, st, w, dx, dy, gap=GAP):
    """静物と、当て方 w = [(線, 級)] の宇宙船を置いた盤面と、確かめる時刻"""
    k, x, y, z = st; c = [np.array(sh[k], np.int64) + [x, y, z]]
    for i, (l, cl) in enumerate(w):
        c.append(SH[Z].at(-gap * i) + [dx * l, dy * l, cl - 60])
    return np.concatenate(c), gap * len(w) + 240


def check(sh, st, w, q, dx, dy, gap=GAP):
    c, T = place(sh, st, w, dx, dy, gap); e = unkey(fast(key(c), T)); k, x, y, z = st
    return np.array_equal(np.unique(e, axis=0), np.unique(np.array(sh[k]) + [x, y, z + q], axis=0))


if __name__ == "__main__":
    o, dx, dy = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); f = sys.argv[4] if len(sys.argv) > 4 else "morph.json"; L.init(os.path.join(o, f)); W = L.W; sh = json.load(open(os.path.join(o, f)))["shapes"]
    E = np.concatenate([np.c_[L.edges(dx * l, dy * l, r), np.full(len(L.H) * 5, l)] for l in (0, 1) for r in range(3)]); E = E[(E[:, 0] != E[:, 1]) | (E[:, 2] != 0)]
    ids, inv = np.unique(E[:, :2], return_inverse=True); inv = inv.reshape(-1, 2); _, lab = connected_components(coo_matrix((np.ones(len(E), np.int32), (inv[:, 0], inv[:, 1])), (len(ids),) * 2), connection="strong"); E = E[lab[inv[:, 0]] == lab[inv[:, 1]]]
    out = collections.defaultdict(dict)
    for a, b, mz, c, l in E.tolist():
        out[a].setdefault((b, mz), (l, c))
    dec = lambda s: (s // (W * W * 15), s // (W * 15) % W - 40, s // 15 % W - 40, s % 15); print("行って戻れる状態", len(out), collections.Counter(len(sh[dec(s)[0]]) for s in out).most_common(5), flush=True)
    R = []
    for s0 in sorted(out, key=lambda s: len(sh[dec(s)[0]])):
        seen = {(s0, 0): None}; cur = [(s0, 0)]; got = {}
        for _ in range(14):
            nx = []
            for s, z in cur:
                for (b, mz), lc in out[s].items():
                    q = z + mz; n = (b, q)
                    if abs(q) > 60 or n in seen:
                        continue
                    seen[n] = ((s, z), lc); nx.append(n)
                    if b == s0 and q % 15 == 0 and q not in got:
                        w, m = [], n
                        while seen[m]:
                            m, x = seen[m][0], seen[m][1]; w.append(x)
                        got[q] = w[::-1]
            cur = nx
            if not cur or len(seen) > 400000:
                break
        g = {q: len(w) for q, w in got.items()}
        if any(q > 0 for q in g) and any(q < 0 for q in g):
            st = dec(s0); c = {q: check(sh, st, w, q, dx, dy) for q, w in got.items()}; R.append([st, {str(q): [w, c[q]] for q, w in got.items()}])
            if len(R) <= 6:
                print(st, len(sh[st[0]]), "セル", {q: (len(w), c[q]) for q, w in got.items()}, flush=True)
        if len(R) >= 40:
            break
    good = [r for r in R if any(int(q) > 0 and v[1] for q, v in r[1].items()) and any(int(q) < 0 and v[1] for q, v in r[1].items())]; print("＋と−の両方が宇宙船を置いて正しい状態", len(good), "/", len(R)); json.dump(good, open(os.path.join(o, f"pm_{dx}_{dy}.json"), "w"))
    for r in sorted(good, key=lambda r: sum(len(v[0]) for v in r[1].values() if v[1]))[:2]:
        print(r)
