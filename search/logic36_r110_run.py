"""3,6/5：logic36_r110.py の置き方で、ルール 110 の回路を M マス並べ、端のない空間で動かして確かめる。
 1. 論理だけの計算（どの銃のどの枠の宇宙船が残るか）が、ルール 110 どおりか
 2. 本物の世代の計算で、すべてのマスの S の列の宇宙船の有無が、論理だけの計算と同じか
はじめの値は、S の列の枠を別の宇宙船（J）で消して与える。端のマスの外は 0。すべての部品を囲む箱から十分離れた宇宙船だけ盤から除く。
usage: python -X utf8 logic36_r110_run.py plan.json M 段数 [seed]"""
import json
import sys
import time

import numba as nb
import numpy as np

import logic36_r110 as R
from logic36 import NBK, key, unkey
from logic36_circuit import DD, GP, P, V, Z, before
from logic36_react import TAB, groups
from logic36 import canon


@nb.njit(cache=True)
def step(cur, m, hk, hc, us, nbk):
    """1 世代。cur[:m] を書きかえ、新しい数を返す"""
    M = len(hk) - 1; u = 0; sh = 64
    while (1 << (64 - sh)) < len(hk):
        sh -= 1
    for i in range(m):
        for j in range(27):
            q = cur[i] + (nbk[j] if j < 26 else 0); h = int(np.uint64(q * np.int64(-7046029254386353131)) >> np.uint64(sh)) & M
            while hk[h] != 0 and hk[h] != q:
                h = (h + 1) & M
            if hk[h] == 0:
                hk[h] = q; us[u] = h; u += 1
            hc[h] += 1 if j < 26 else 64
        if u + 27 > M or u >= len(cur):                                     # 表が埋まりきると、空きを探す輪が終わらなくなる
            raise MemoryError("hash table is full")
    m = 0
    for i in range(u):
        h = us[i]; c = hc[h]
        if c == 5 or c == 67 or c == 70:
            cur[m] = hk[h]; m += 1
        hk[h] = 0; hc[h] = 0
    return m


class Sim:
    def __init__(self, cells, bits=25):
        k = key(cells); self.cur = np.empty(6_000_000, np.int64); self.m = len(k); self.cur[:self.m] = k
        self.hk = np.zeros(1 << bits, np.int64); self.hc = np.zeros(1 << bits, np.int32); self.us = np.empty(1 << bits, np.int64); self.t = 0

    def run(self, n):
        for _ in range(n):
            self.m = step(self.cur, self.m, self.hk, self.hc, self.us, NBK); assert self.m < 5_500_000
        self.t += n

    def cells(self):
        return unkey(self.cur[:self.m])


class Logic:
    """論理だけの計算：bit(列, マス, 枠, 場所) ＝ その場所をこえた宇宙船があるか"""

    def __init__(self, pl, M, J=()):
        self.L = {k: (tuple(v[0]), v[1], np.array(v[2])) for k, v in pl["L"].items()}; self.T, self.K, self.M, self.J = np.array(pl["T"]), pl["K"], M, set(J); self.by = {k: [] for k in self.L}; self.memo = {}
        for a, b, j in pl["kill"]:
            A, B = self.L[a], self.L[b]; ka = np.dot(B[2] - A[2] - j * self.T, A[0]) / 15; kb = np.dot(A[2] + j * self.T - B[2], B[0]) / 15
            self.by[b].append((kb, a, j, ka, self.K if b == "S" else 0))
        self.k0 = {b: min(v)[0] for b, v in self.by.items()}; self.s0 = {}

    def bit(self, nm, i, s, k=1e9):
        if not 0 <= i < self.M or s < self.s0[nm]:
            return 0
        if nm == "S" and (i, s) in self.J:
            return 0
        w = (nm, i, s, sum(x[0] < k - 1 for x in self.by[nm]))
        if w not in self.memo:
            self.memo[w] = int(not any(self.bit(a, i + j, s - sh, ka) for kb, a, j, ka, sh in sorted(self.by[nm], key=lambda x: x[0]) if kb < k - 1))
        return self.memo[w]


def setup(pl, M, G, seed):
    """銃と、はじめの値を決める宇宙船を置く"""
    rng = np.random.default_rng(seed); Q = Logic(pl, M); T = Q.T; guns = {}
    for nm, l in Q.L.items():
        k0 = int(np.floor(Q.k0[nm])) - (8 if nm == "S" else 0); c, s0 = R.place((l[0], l[1] + P * k0, l[2] + 15 * k0 * V(*l[0])), 200); Q.s0[nm] = s0; guns[nm] = c
    a = max(Q.s0.values()); a = max(a, Q.s0["S"] + 4); q = Logic(pl, 9); q.s0 = Q.s0; sl = [s for s in range(a, Q.s0["S"] + Q.K) if q.bit("S", 4, s)]      # ちゃんと使える独立な組
    J = {(i, s) for i in range(M) for s in sl if rng.random() < .5}; Q.J = J; k = int(np.floor(Q.k0["S"])) - 5; S = Q.L["S"]; best = None
    for d in R.perp(Z):
        for L in R.LK(d, Z)[:: 7]:
            j = before(S, L, k, d); j = (j[0], int(j[1]), np.asarray(j[2]))
            if not any(R.clash(j, l, T, False, {0} if n == "S" else ()) for n, l in Q.L.items()):
                best = j; break
        if best:
            break
    return Q, guns, sl, best


def main():
    pl = json.load(open(sys.argv[1])); pl = pl[int(sys.argv[5])] if isinstance(pl, list) and len(sys.argv) > 5 else pl[0] if isinstance(pl, list) else pl
    M, G = int(sys.argv[2]), int(sys.argv[3]); R.init("results/logic36_parts"); Q, guns, sl, jl = setup(pl, M, G, int(sys.argv[4]) if len(sys.argv) > 4 else 1); K = Q.K
    row = lambda s: [Q.bit("S", i, s) for i in range(M)]; rule = lambda c: [110 >> (4 * (c[i - 1] if i else 0) + 2 * c[i] + (c[i + 1] if i < M - 1 else 0)) & 1 for i in range(M)]
    bad = sum(row(s + g * K + K) != rule(row(s + g * K)) for s in sl for g in range(G)); nb_ = {(4 * (r[i - 1] if i else 0) + 2 * r[i] + (r[i + 1] if i < M - 1 else 0)) for s in sl for g in range(G) for r in [row(s + g * K)] for i in range(M)}
    print("K", K, "T", Q.T.tolist(), "銃", len(guns) * M, "独立な組", len(sl), "論理だけ：ルール 110 と違う行", bad, "/", len(sl) * G, "出てきた 3 マスの組", len(nb_), "J", jl is not None, flush=True)
    if len(sys.argv) > 6 or jl is None or bad:
        return
    from logic36_circuit import SH
    parts = [c + i * Q.T for c in guns.values() for i in range(M)] + [SH[jl[0]].at(-jl[1] - GP * s) + jl[2] + i * Q.T for i, s in Q.J]
    c0 = np.concatenate(parts); assert len(np.unique(c0, axis=0)) == len(c0), "部品が重なった"; core = np.concatenate([c for c in parts[:len(guns) * M]]); pts = [core]
    for nm, l in Q.L.items():                                              # ぶつける場所をすべて含む箱
        ks = [x[0] for x in Q.by[nm]]; pts += [np.array([l[2] + 15 * k * V(*l[0]) + i * Q.T for k in (min(ks), max(ks)) for i in range(M)])]
    kS = max(np.dot(Q.L[b][2] - j * Q.T - Q.L["S"][2], Z) / 15 for a, b, j in pl["kill"] if a == "S") + 4; kS = int(np.ceil(kS)); S = Q.L["S"]
    pts += [np.array([S[2] + 15 * kS * V(*Z) + i * Q.T for i in range(M)])]; pts = np.concatenate(pts); lo, hi = pts.min(0) - 80, pts.max(0) + 80
    last = sl[-1] + G * K; Tend = S[1] + GP * last + P * (kS + 1); print("はじめ", len(c0), "セル、箱", (hi - lo).astype(int).tolist(), "世代", Tend, flush=True)
    C = Sim(c0); t0 = time.time(); ng = []; n = 0; s = sl[0]; far = lambda c: c[np.all((c >= lo - 2500 * 0 - 60) & (c <= hi + 60), 1)]
    np.save("results/logic36_parts/r110_start.npy", c0)
    while s <= last:
        t = int(S[1] + GP * s + P * kS); C.run(t - C.t); c = C.cells()
        for i in range(M):
            e = SH[Z].at(t - S[1] - GP * s) + S[2] + i * Q.T; b = c[np.all((c >= e.min(0) - 5) & (c <= e.max(0) + 5), 1)]
            got = 0 if len(b) == 0 else 1 if len(b) == len(e) and set(map(tuple, b.tolist())) == set(map(tuple, e.tolist())) else -1
            n += 1
            if got != Q.bit("S", i, s):
                ng.append((i, s, got, Q.bit("S", i, s)))
        if (s - sl[0]) % 8 == 0 and C.t > 0:                                # 箱の外へ 60 マス以上出たまとまりだけを除く
            if not any(b.any() for b in [np.zeros(1)]):
                J_left = min((-jl[1] - GP * x for x in [0]), default=0)
            v = V(*jl[0]); up = (c - lo) @ v if v.sum() > 0 else (hi - c) @ -v
            keep = np.all((c >= lo - 60) & (c <= hi + 60), 1) | _upstream(c, jl, Q, M, C.t); c = c[keep]; C.m = len(c); C.cur[:C.m] = key(c)
        if (s - sl[0]) % 40 == 0 or ng:
            print(f"枠 {s}/{last} 世代 {C.t} セル {C.m} 比べた {n} 違い {len(ng)} {ng[:4]} {time.time() - t0:.0f} 秒", flush=True)
        if len(ng) > 6:
            break
        s += 1
    print("結果", "★ すべて一致" if not ng else "違いあり", "比べた", n, "違い", len(ng), "世代", C.t, f"{time.time() - t0:.0f} 秒")


def _upstream(c, jl, Q, M, t):
    """これから S を消しに来る J の宇宙船は、箱の外でも残す"""
    ok = np.zeros(len(c), bool); d = V(*jl[0]); a = [abs(v) for v in jl[0]].index(1); o = [v for v in range(3) if v != a]
    for i in range(M):
        q = jl[2] + i * Q.T; kx = np.dot(Q.L["S"][2] + i * Q.T, d); ok |= (np.abs(c[:, o] - q[o]) <= 12).all(1) & (c @ d < kx + 20)
    return ok


if __name__ == "__main__":
    main()
