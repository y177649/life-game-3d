"""3,6/5：直角の 2 隻の衝突（seeds.npy）に 3 隻目を無作為の位置・時刻で当て、新しい線に出る宇宙船か、級の余り（mod 3）の変化を探す。
GPU：64³ の箱で動かし、壁から出たセルの場所を記録する。元の 3 本の線の外から出たものだけを、CPU が端のない空間で確かめる。
usage: python -X utf8 logic36_three.py DIR 秒 [乱数の種]"""
import collections
import ctypes as C
import json
import os
import sys
import time
from multiprocessing import Pool

from logic36_react import NB27, TAB, groups, line, sim                    # スレッド数の設定のため numpy より先
import numpy as np

from logic36 import X, Z, canon, key, unkey
from logic36_circuit import DD, SH, V

N, GEN, MARGIN = 64, 120, 1                                             # 箱の大きさ、世代数、線の足跡の余白
DA = np.array(DD, np.int64); AX = np.abs(DA).argmax(1)
W = max(len(f) for d in DD for f in SH[d].frames)
FR = np.array([[np.concatenate([f, np.repeat(f[:1], W - len(f), 0)]) for f in SH[d].frames] for d in DD], np.int64)   # (向き, 位相, セル, 3)
LO, HI = FR.min((1, 2)), FR.max((1, 2)); IX, IZ = list(DD).index(X), list(DD).index(Z)


FR = FR.astype(np.int32); FL, FH = FR.min(2).astype(np.int64), FR.max(2).astype(np.int64)                     # 位相ごとの外枠


def make(S, n, rng):
    """種を n 個ほど試し、箱に収まり離れているものを返す：セル (m, 3W, 3)、向き (m, 3)、位相 (m, 3)、位置 (m, 3, 3)"""
    s = S[rng.integers(len(S), size=n)]; ph, p, t = s[:, 0], s[:, 1:4], s[:, 4]; b = 20 * rng.integers(0, 2, n); r = np.arange(n)
    di = np.stack([np.full(n, IX), np.full(n, IZ), rng.integers(len(DD), size=n)], 1); f = np.stack([t - b, t + ph - b, rng.integers(20, size=n)], 1)
    q = np.zeros((n, 3, 3), np.int64); q[:, 1] = p; mv = 15 * (f // 20)[:, :, None] * DA[di]; lo, hi = FL[di, f % 20] + mv, FH[di, f % 20] + mv; m = (lo + hi) // 2
    ca, cb = m[:, 0], m[:, 1] + p; c = np.stack([cb[:, 0], (ca[:, 1] + cb[:, 1]) // 2, ca[:, 2]], 1); T = (cb[:, 0] - ca[:, 0]) / 0.75; e = di[:, 2]; ax = AX[e]
    D = np.clip(np.round(0.75 * (T + rng.integers(-12, 40, n))), 9, 25).astype(np.int64); q[:, 2] = c - m[:, 2] + rng.integers(-9, 10, (n, 3))
    q[r, 2, ax] = c[r, ax] - m[r, 2, ax] - DA[e, ax] * D + rng.integers(-1, 2, n); q += (N // 2 - c)[:, None]; lo += q; hi += q
    far = lambda i, j: ((hi[:, i] + 4 < lo[:, j]) | (lo[:, i] - 4 > hi[:, j])).any(1)
    ok = np.flatnonzero((lo >= 2).all((1, 2)) & (hi <= N - 3).all((1, 2)) & far(0, 2) & far(1, 2))[:4096]
    di, f, q = di[ok], f[ok], q[ok]; mv = (mv[ok] + q).astype(np.int32)
    return (FR[di, f % 20] + mv[:, :, None]).reshape(len(ok), 3 * W, 3), di, f, q


def check(a):
    """CPU で、端のない空間で確かめる"""
    dirs, phs, qs = a; own = [line(DD[d], -int(p), np.array(q)) for d, p, q in zip(dirs, phs, qs)]
    k = sim(np.sort(key(np.concatenate([SH[DD[d]].at(int(p)) + np.array(q) for d, p, q in zip(dirs, phs, qs)]))), 240, NB27, 900)
    if len(k) == 0 or len(k) > 500:
        return []
    ships, st, bad, out = [], [], 0, []
    for g in groups(unkey(k)):
        e = TAB.get(canon(g))
        if e:
            ships.append(line(e[0], 240 - e[1], g.min(0) - e[2]))
        elif len(g) <= 60 and np.array_equal(sim(np.sort(key(g)), 1, NB27, 700), np.sort(key(g))):
            st.append(g.tolist())
        else:
            bad += 1
    for l in ships:
        x = [abs(v) for v in l[0]].index(1); par = [w for w in own if abs(w[0][x]) == 1 and all(w[2][i] == l[2][i] for i in range(3) if i != x)]
        if not par:
            kind = "新しい線"
        elif any((l[2][x] - w[2][x]) * w[0][x] % 3 == (0 if list(w[0]) == l[0] else 2) for w in par):
            continue
        else:
            kind = "余りが変わる"
        out.append([kind, bad, st, l, ships, own])
    return out


class Gpu:
    def __init__(self, batch):
        import gungpu as G
        self.G = G; G.KERNEL = G.KERNEL.replace("W* __restrict__ b, int nwords,", "W* __restrict__ b, W* __restrict__ tr, int nwords,", 1).replace("    b[i] = nw;\n", "    b[i] = nw;\n    if (killed) tr[i] |= killed;\n", 1)
        assert "tr[i] |= killed" in G.KERNEL
        self.k = G.Kernels("3,6/5", N, N, N); self.B = batch; self.nw = batch * N * N; self.st = C.c_void_p(); G._chk(G.cu.cuStreamCreate(C.byref(self.st), 1), "stream")
        self.w = [G._alloc(self.nw * 8), G._alloc(self.nw * 8)]; self.tr = G._alloc(self.nw * 8); self.h, self.kh = G._alloc(batch * 16), G._alloc(batch * 16)
        self.buf = G._host(self.nw, C.c_uint64)

    def run(self, cells, gen=GEN):
        """戻り値：（最後の盤面, 壁から出たセル）を (種, x, y) のワードで。"""
        G, cu = self.G, self.G.cu; n = len(cells); self.buf[:] = 0; i = (np.arange(n)[:, None] * N + cells[:, :, 0]) * N + cells[:, :, 1]
        np.bitwise_or.at(self.buf, i.ravel(), np.uint64(1) << cells[:, :, 2].ravel().astype(np.uint64))
        G._chk(G.gpu3d.cu.cuMemcpyHtoDAsync_v2(self.w[0].value, self.buf.ctypes.data, self.nw * 8, self.st), "HtoD")
        for p, m in ((self.tr, self.nw * 2), (self.h, self.B * 4), (self.kh, self.B * 4)):
            G._chk(cu.cuMemsetD32Async(p.value, 0, m, self.st), "memset")
        for g in range(gen):
            G._launch(self.k.fn["step"], self.nw, self.st, self.w[0], self.w[1], self.tr, C.c_int(self.nw), self.h, self.kh, C.c_int(g % 4), C.c_int(4), C.c_int(self.B)); self.w.reverse()
        G._chk(cu.cuStreamSynchronize(self.st), "sync"); out = []
        G._chk(cu.cuMemcpyDtoH_v2(self.buf.ctypes.data, self.tr.value, self.nw * 8), "DtoH")
        return self.buf


def exits(tr):
    """壁から出たセル → (種, セル)"""
    i = np.flatnonzero(tr); b = np.unpackbits(tr[i].view(np.uint8).reshape(-1, 8), axis=1, bitorder="little"); j, z = np.nonzero(b); i = i[j]
    return i // (N * N), np.stack([i // N % N, i % N, z], 1)


def strange(n, s, c, di, q):
    """元の 3 本の線の足跡の外から出たセルの数（種ごと）"""
    ok = np.zeros(len(s), bool)
    for j in range(3):
        d = di[s, j]; lo, hi = LO[d] + q[s, j] - MARGIN, HI[d] + q[s, j] + MARGIN; r = np.arange(len(s))
        inl = (c >= lo) & (c <= hi); inl[r, AX[d]] = True; ok |= inl.all(1)
    return np.bincount(s[~ok], minlength=n)


if __name__ == "__main__":
    o, lim = sys.argv[1], float(sys.argv[2]); rng = np.random.default_rng(int(sys.argv[3]) if len(sys.argv) > 3 else 0); S = np.load(os.path.join(o, "seeds.npy"))[:, 2:7].astype(np.int64)
    g = Gpu(4096); cnt, R, jobs = collections.Counter(), [], []; hist = collections.Counter()
    with Pool(8) as p:
        t0 = time.time()
        while time.time() - t0 < lim:
            cells, di, ph, q = (v[:4096] for v in make(S, 40000, rng)); n = len(cells); s, c = exits(g.run(cells)); m = strange(n, s, c, di, q); cnt["試した"] += n
            hit = np.flatnonzero(m >= 4); cnt["GPU の候補"] += len(hit)
            jobs.append(p.map_async(check, [(di[i].tolist(), ph[i].tolist(), q[i].tolist()) for i in hit], 8))
            while jobs and (len(jobs) > 6 or jobs[0].ready()):
                for r in jobs.pop(0).get():
                    R += r
        for j in jobs:
            for r in j.get():
                R += r
    for r in R:
        cnt[r[0], "きれい" if not r[1] else "動くものが残る", "静物 %d" % len(r[2]), "宇宙船 %d" % len(r[4])] += 1
    json.dump(R, open(os.path.join(o, "three.json"), "w")); print(f"{time.time() - t0:.0f} 秒")
    for k, v in cnt.most_common(40):
        print(v, k)
