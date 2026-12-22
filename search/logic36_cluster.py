"""3,6/5：広い盤面を、近似なしで速く計算する。セルを塊に分け、塊ごとの n 世代後の形を覚えて使い回す。
正しさ：1 世代で影響が届くのは 1 マス。セルどうしが（間の空きで）2n マスより離れた塊（の組）は、n 世代の間、どのマスも両方には隣りあわないので、別々に計算してよい（PROOF_TURING.md の補題 1）。
2n マス以内に近づいた塊は、まとめて 1 つの組としてセルから計算し、その結果も組ごとに覚える。"""
import numba as nb
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from logic36_module import run

N = 4                                                                       # 1 回に進める世代
CELL = 28                                                                   # 近い組を探す升目の大きさ。塊の大きさ + 2n がこれより大きい塊は「大きい塊」として別に扱う


@nb.njit(cache=True)
def pairs(pos, size, w, C=CELL):
    """箱のすき間（間にある空きのマスの数）が w 以下の組。組の中と一覧の順番は決めていない。
    小さい塊の箱は 1 辺 C - w 以下。小さい塊どうしが近ければ、角の座標の差は C 以下なので、角の升目は同じか隣。
    大きい塊 i と小さい塊 j が近ければ、j の角は、どの軸でも pos[i] - C 以上、pos[i] + size[i] + w 以下にある。"""
    m = len(pos); H = 1
    while H < 2 * m + 16:
        H *= 2
    head = np.full(H, -1, np.int64); nxt = np.full(m, -1, np.int64); out = np.empty((4 * m + 16, 2), np.int64); k = 0; g3 = np.empty((m, 3), np.int64); big = np.empty(m, np.int64); nb_ = 0; small = np.empty(m, np.bool_)
    h = lambda x, y, z: ((x * 73856093) ^ (y * 19349663) ^ (z * 83492791)) & (H - 1)
    for i in range(m):
        small[i] = max(size[i, 0], size[i, 1], size[i, 2]) + w <= C
        for d in range(3):
            g3[i, d] = pos[i, d] // C
        if small[i]:
            q = h(g3[i, 0], g3[i, 1], g3[i, 2]); nxt[i] = head[q]; head[q] = i
        else:
            big[nb_] = i; nb_ += 1

    def near(i, j):
        for d in range(3):
            if pos[i, d] - pos[j, d] - size[j, d] > w or pos[j, d] - pos[i, d] - size[i, d] > w:
                return False
        return True
    for i in range(m):                                                      # 小さい塊どうし：同じ升目と、27 升のうち片側の 13 升
        if not small[i]:
            continue
        a, b, c = g3[i]
        for e in range(13, 27):
            x, y, z = a + e // 9 - 1, b + e // 3 % 3 - 1, c + e % 3 - 1; j = head[h(x, y, z)]
            while j >= 0:
                if g3[j, 0] == x and g3[j, 1] == y and g3[j, 2] == z and (e > 13 or j < i) and near(i, j):
                    if k == len(out):
                        out = np.concatenate((out, np.empty_like(out)))
                    out[k, 0] = i; out[k, 1] = j; k += 1
                j = nxt[j]
    for u in range(nb_):
        i = big[u]; lo = [(pos[i, d] - C) // C for d in range(3)]; hi = [(pos[i, d] + size[i, d] + w) // C for d in range(3)]
        for v in range(u):                                                  # 大きい塊どうし：全部比べる
            if near(i, big[v]):
                if k == len(out):
                    out = np.concatenate((out, np.empty_like(out)))
                out[k, 0] = i; out[k, 1] = big[v]; k += 1
        if (hi[0] - lo[0] + 1) * (hi[1] - lo[1] + 1) * (hi[2] - lo[2] + 1) > m:      # 升目が塊より多いほど大きい：小さい塊の全部と比べる
            for j in range(m):
                if small[j] and near(i, j):
                    if k == len(out):
                        out = np.concatenate((out, np.empty_like(out)))
                    out[k, 0] = i; out[k, 1] = j; k += 1
            continue
        for x in range(lo[0], hi[0] + 1):
            for y in range(lo[1], hi[1] + 1):
                for z in range(lo[2], hi[2] + 1):
                    j = head[h(x, y, z)]
                    while j >= 0:
                        if g3[j, 0] == x and g3[j, 1] == y and g3[j, 2] == z and near(i, j):
                            if k == len(out):
                                out = np.concatenate((out, np.empty_like(out)))
                            out[k, 0] = i; out[k, 1] = j; k += 1
                        j = nxt[j]
    return out[:k]


BIG = 400_000                                                               # これより多いセルは、分けてから塊にする


class Board:
    def __init__(self, n=N):
        self.n = n; self.ids = {}; self.shape = []; self.size = np.zeros((0, 3), np.int64); self.cnt = np.zeros(0, np.int64); self.next = []; self.group = {}; self.close = {}; self.id = np.zeros(0, np.int64); self.pos = np.zeros((0, 3), np.int64); self.t = 0; self.table()

    def split(self, c):
        """セル → [(塊の番号, 位置)]。2n マス以内でつながるものを 1 つの塊にする"""
        if not len(c):
            return []
        if len(c) > BIG:                                                    # 一度に組を並べるとメモリが足りなくなる（650 万セルで 10 GB 以上）ので、荒い升目でつながらない所で分けてから計算する。塊の分け方は変わらない
            v, w = np.unique(c // (2 * self.n), axis=0, return_inverse=True); w = w.ravel(); q = cKDTree(v).query_pairs(1, p=np.inf, output_type="ndarray"); lab = connected_components(coo_matrix((np.ones(len(q)), (q[:, 0], q[:, 1])), shape=(len(v),) * 2), directed=False)[1][w]; o = np.argsort(lab, kind="stable"); part, m, out = [], 0, []
            for g in np.split(c[o], np.flatnonzero(np.diff(lab[o])) + 1):
                part.append(g); m += len(g)
                if m > BIG // 2:
                    out += self.exact(np.concatenate(part)); part, m = [], 0
            return out + (self.exact(np.concatenate(part)) if part else [])
        return self.exact(c)

    def exact(self, c):
        pr = cKDTree(c).query_pairs(2 * self.n, p=np.inf, output_type="ndarray"); k, lab = connected_components(coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(len(c),) * 2), directed=False); o = np.argsort(lab, kind="stable"); out = []
        for g in np.split(c[o], np.flatnonzero(np.diff(lab[o])) + 1):
            p = g.min(0); s = g - p; s = s[np.lexsort(s.T[::-1])]; key = s.astype(np.int16).tobytes(); i = self.ids.get(key)
            if i is None:
                i = self.ids[key] = len(self.shape); self.shape.append(s); self.next.append(None); self.dirty = True
            out.append((i, *p.tolist()))
        return out

    def table(self):
        """番号で引ける表を作り直す"""
        self.dirty = False; self.size = np.array([s.max(0) + 1 for s in self.shape], np.int64).reshape(-1, 3); self.cnt = np.array([len(s) for s in self.shape], np.int64)
        self.nn = np.array([-1 if x is None else len(x) for x in self.next], np.int64); self.st = np.r_[0, np.cumsum(np.maximum(self.nn, 0))]; f = [y for x in self.next if x for y in x]; self.ch = np.array(f, np.int64).reshape(-1, 4)

    def add(self, c):
        """セル c（ほかの塊と重ならないこと）を足す"""
        x = np.array(self.split(np.asarray(c, np.int64)), np.int64).reshape(-1, 4); self.id = np.r_[self.id, x[:, 0]]; self.pos = np.r_[self.pos, x[:, 1:]]; self.table()

    def cells(self, m=None):
        ix = range(len(self.id)) if m is None else np.flatnonzero(m); r = [self.shape[self.id[i]] + self.pos[i] for i in ix]; return np.concatenate(r) if r else np.zeros((0, 3), np.int64)

    def near(self):
        """箱のすき間が 2n マス以下の組"""
        s = self.size[self.id]
        pr = pairs(self.pos, s, 2 * self.n)                                 # 箱が近い組のうち、セルどうしも 2n マス以内のものだけ（すき間 2n マス = 座標の差 2n + 1 まで）
        if not len(pr):
            return pr
        a, b = pr[:, 0], pr[:, 1]; k = np.c_[self.id[a], self.id[b], self.pos[b] - self.pos[a]]; ok = np.empty(len(k), bool)
        for q, x in enumerate(map(tuple, k.tolist())):
            v = self.close.get(x)
            if v is None:
                v = self.close[x] = bool(np.isfinite(cKDTree(self.shape[x[0]]).query(self.shape[x[1]] + np.array(x[2:]), p=np.inf, distance_upper_bound=2 * self.n + 1.5)[0]).any())
            ok[q] = v
        return pr[ok]

    def step(self):
        """n 世代進める"""
        if self.t % (64 * self.n) < self.n and len(self.id):                # 近くの塊を近くの番地に並べ直す（メモリの読み込みが速くなるだけで、結果は変わらない）
            g = self.pos // CELL; o = np.lexsort((g[:, 2], g[:, 1], g[:, 0])); self.id, self.pos = self.id[o], self.pos[o]
        pr = self.near(); m = len(self.id); solo = np.ones(m, bool); add = []
        if len(pr):
            solo[pr.ravel()] = False; u = np.flatnonzero(~solo); ix = np.full(m, -1); ix[u] = np.arange(len(u)); k, lab = connected_components(coo_matrix((np.ones(len(pr)), (ix[pr[:, 0]], ix[pr[:, 1]])), shape=(len(u),) * 2), directed=False)
            i, p = self.id[u], self.pos[u]; o = np.lexsort((p[:, 2], p[:, 1], p[:, 0], i, lab)); u, lab, i, p = u[o], lab[o], i[o], p[o]; b = np.r_[0, np.flatnonzero(np.diff(lab)) + 1, len(u)]; q = p[b[:-1]]; rel = np.c_[i, p - np.repeat(q, np.diff(b), 0)]
            got = []; b = b.tolist()
            for j in range(len(b) - 1):
                r = rel[b[j]:b[j + 1]]; key = r.tobytes(); v = self.group.get(key)
                if v is None:
                    v = self.group[key] = np.array(self.split(run(np.concatenate([self.shape[x[0]] + x[1:] for x in r]), self.n, 10**7)), np.int64).reshape(-1, 4)
                got.append(v)
            v = np.concatenate(got); v[:, 1:] += np.repeat(q, [len(x) for x in got], 0); add.append(v)
        i, p = self.id[solo], self.pos[solo]; new = np.unique(i[self.nn[i] < 0])
        for x in new:
            self.next[x] = self.split(run(self.shape[x], self.n, 10**7))
        if len(new) or self.dirty:
            self.table()
        c = self.nn[i]; tot = int(c.sum()); w = np.repeat(np.arange(len(i)), c); j = np.arange(tot) - np.repeat(np.cumsum(c) - c, c) + self.st[i][w]; ch = self.ch[j]; x = np.c_[ch[:, 0], p[w] + ch[:, 1:]]; x = np.concatenate([x] + add) if add else x
        self.id, self.pos = x[:, 0], x[:, 1:]; self.t += self.n

    def population(self):
        return int(self.cnt[self.id].sum())
