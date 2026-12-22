"""3,6/5：2 つの物の衝突の最終結果をすべて分類する（端のない空間、CPU）。
  head : 向かい合う 2 隻  perp : 直角の 2 隻（seeds.npy）  still : 宇宙船と静物（morph.json の形）
結果が宇宙船と静物だけになったものを react_KIND.json に書く：[条件, [[向き, τ, q], ...], [静物のセル, ...]]
宇宙船の線 (d, τ, q) は、時刻 t に SH[d].at(t-τ)+q。衝突の条件は head/still は時刻 0、perp は seeds の時刻のまま。

usage: python -X utf8 logic36_react.py head|perp|still DIR
"""
import collections
import json
import os
import sys
import time
from multiprocessing import Pool

# 子の処理ごとに、使わないスレッドの分まで約 1 GB を予約するのを防ぐ（numpy より先に置く）
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numba as nb
import numpy as np

from logic36 import NBK, P, X, Z, canon, key, orients, unkey
from logic36_circuit import DD, SH, V

NB27 = np.concatenate([NBK, [0]]).astype(np.int64)
NZ = (0, 0, -1)
TAB = {canon(f): (d, i, f.min(0)) for d in DD for i, f in enumerate(SH[d].frames)}


@nb.njit(cache=True)
def sim(k, n, nbk, cap):
    """n 世代。セルが cap を超えたら（表に入りきらないときも）空を返す"""
    M = 32767; hk = np.zeros(M + 1, np.int64); hc = np.zeros(M + 1, np.int32); us = np.empty(M + 1, np.int32)
    cur = np.empty(cap * 27 + 27, np.int64); m = len(k); cur[:m] = k
    for _ in range(n):
        if m > cap:
            return cur[:0].copy()
        u = 0
        for i in range(m):
            for j in range(27):
                q = cur[i] + nbk[j]; h = (q * np.int64(-7046029254386353131) >> 40) & M
                while hk[h] != 0 and hk[h] != q:
                    h = (h + 1) & M
                if hk[h] == 0:
                    hk[h] = q; us[u] = h; u += 1
                hc[h] += 1 if j < 26 else 64
            if u + 27 > M:                                                  # 表が埋まる前に、cap を超えたのと同じ扱いで打ち切る
                return cur[:0].copy()
        m = 0
        for i in range(u):
            h = us[i]; c = hc[h]
            if c == 5 or c == 67 or c == 70:
                cur[m] = hk[h]; m += 1
            hk[h] = 0; hc[h] = 0
    return np.sort(cur[:m])


def groups(c, r=7):
    out, rest = [], np.ones(len(c), bool)
    while rest.any():
        g = np.zeros(len(c), bool); i = np.argmax(rest); g[i] = True; fr = c[[i]]
        while len(fr):
            nw = (np.abs(c[None] - fr[:, None]).max(2).min(0) <= r) & ~g & rest; g |= nw; fr = c[nw]
        out.append(c[g]); rest &= ~g
    return out


def line(d, tau, q):
    j = int(np.dot(q, d)) // 15
    return [list(map(int, d)), int(tau) - P * j, [int(v) for v in np.asarray(q) - 15 * j * V(*d)]]


def classify(cells, T=160):
    k = sim(np.sort(key(np.concatenate(cells))), T, NB27, 700)
    if len(k) == 0 or len(k) > 320:
        return None
    ships, still = [], []
    for g in groups(unkey(k)):
        e = TAB.get(canon(g))
        if e:
            ships.append(line(e[0], T - e[1], g.min(0) - e[2]))
        elif len(g) <= 40 and np.array_equal(sim(np.sort(key(g)), 1, NB27, 700), np.sort(key(g))):
            still.append(g.tolist())
        else:
            return None
    return ships, still


SHAPES = None


def job(a):
    kind, c = a
    if kind == "head":                                             # +z の位相 0 が原点、-z の位相 ph が (dx, dy, z)
        dx, dy, ph, z = c; r = classify([SH[Z].at(0), SH[NZ].at(ph) + [dx, dy, z]]); own = [line(Z, 0, V(0, 0, 0)), line(NZ, -ph, V(dx, dy, z))]
    elif kind == "perp":
        ph, px, py, pz, t = c; r = classify([SH[X].at(t), SH[Z].at(t + ph) + [px, py, pz]], 160 + 0)
        own = [line(X, -t, V(0, 0, 0)), line(Z, -t - ph, V(px, py, pz))]
    else:
        k, dx, dy, dz = c; r = classify([np.array(SHAPES[k], np.int64), SH[Z].at(0) + [dx, dy, dz]]); own = [line(Z, 0, V(dx, dy, dz))]
    if r is None or (kind != "still" and all(o in r[0] for o in own)) or (kind == "still" and own[0] in r[0] and len(r[0]) == 1):
        return None
    return [list(map(int, c)), r[0], r[1], own]


def init(s):
    global SHAPES
    SHAPES = s


def main():
    kind, o = sys.argv[1], sys.argv[2]; t0 = time.time(); shapes = None
    if kind == "head":
        f = np.concatenate(SH[Z].frames)[:, :2]; lo, hi = f.min(0), f.max(0); w = int((hi - lo).max()) + 2; J = []
        top = max(int(x[:, 2].max()) for x in SH[Z].frames); bot = min(int(x[:, 2].min()) for x in SH[NZ].frames)
        cz = lo + hi                                                 # 中心の 2 倍
        g = np.concatenate(SH[NZ].frames)[:, :2]; cn = g.min(0) + g.max(0)
        for ax in range(-w, w + 1):
            for ay in range(-w, w + 1):
                if not (ax >= ay >= 0):                              # 回転と鏡で同じもの
                    continue
                dx, dy = (cz - cn) // 2 + [ax, ay]
                J += [("head", (int(dx), int(dy), ph, top - bot + 3 + z)) for ph in range(20) for z in range(30)]
    elif kind == "perp":
        S = np.load(os.path.join(o, "seeds.npy")); J = [("perp", tuple(map(int, s[[2, 3, 4, 5, 6]]))) for s in S]
    else:
        shapes = json.load(open(os.path.join(o, "morph.json")))["shapes"]; J, seen = [], set(); fr = np.concatenate(SH[Z].frames); lo, hi = fr.min(0), fr.max(0)
        for k, c in enumerate(shapes):
            c = np.array(c, np.int64); kk = min(canon(c @ m.T) for m in orients() if m[2, 2] == 1)
            if kk in seen:
                continue
            seen.add(kk); s = c.max(0) + 1
            J += [("still", (k, dx, dy, -(int(SH[Z].frames[0][:, 2].max()) + 4 + dz))) for dx in range(-hi[0] - 1, s[0] - lo[0] + 1) for dy in range(-hi[1] - 1, s[1] - lo[1] + 1) for dz in range(15)]
    print(kind, f"{len(J):,} 通り", flush=True)
    def lab(r):
        own = r[3]; s = []
        for l in r[1]:
            t = "そのまま" if l in own else ""
            if not t:
                par = [x for x in own if [abs(v) for v in x[0]] == [abs(v) for v in l[0]]]
                ax = int(np.argmax(np.abs(l[0]))); lat = [i for i in range(3) if i != ax]
                t = ("同じ線" if any(all(x[2][i] == l[2][i] for i in lat) for x in par) else "新しい線") + ("" if par and l[0] in [x[0] for x in par] else "・別の向き")
            s.append(t)
        return tuple(sorted(s)), len(r[2])
    n, cnt = 0, collections.Counter(); f = os.path.join(o, f"react_{kind}.json")
    with Pool(10, init, (shapes,)) as p, open(f + ".tmp", "w") as w:     # 結果はためずに順に書く
        for r in p.imap_unordered(job, J, 200):
            if r:
                w.write(("[" if n == 0 else ",\n") + json.dumps(r)); n += 1; cnt[lab(r)] += 1
        w.write("]" if n else "[]")
    os.replace(f + ".tmp", f)
    print(f"{time.time() - t0:.0f} 秒。きれいな結果 {n}", flush=True)
    for k, v in cnt.most_common(25):
        print(v, k)


if __name__ == "__main__":
    main()
