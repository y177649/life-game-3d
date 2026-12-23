"""3,6/5：logic36_cluster.py の計算を、「48 世代（1 枠）前と違う所」だけ計算し直して速くする（近似なし）。
考え方：機械は、信号の変わり目を除いて、周期 48 で同じ形をくり返す。S(t) を時刻 t の塊の集まり、F を 4 世代進める計算（logic36_cluster.py の Board.step）とすると、S(t+4) = F(S(t))、S(t-44) = F(S(t-48))。
  F は、近い塊の組（連結成分）ごとに決まる。S(t) と S(t-48) の両方に同じ組があれば、その組から出る塊も同じ。だから、S(t+4) は、S(t-44) から「片方にしかない組から出た塊」を入れかえるだけで求まる。
  48 世代ぶん（12 個）の盤面を持っておき、違う塊と、それと（どちらかの盤面で）つながる塊だけを調べる。組の計算と塊の分け方は Board と同じ関数・同じ表を使う。
範囲の外の宇宙船を除く cull は、logic36_whole.py と同じ 400 世代ごとにかけ、除いた塊も「48 世代前と違う塊」に入れる。毎回かけると、境目をまたぐ宇宙船の切れ方が変わり、logic36_whole.py と全部のセルでは一致しなかった（12月23日）。
比べる：python logic36_delta_check.py
usage: logic36_whole.py と同じ：python -X utf8 logic36_delta.py DIR 置き方 はじめの数,… コマの数 記録.json [再開する途中の形.npz]
再開すると、照合した数は、途中の形に書いてある数から続ける（書いていない古い形なら、環境変数 COMPARED で渡す）"""
import hashlib
import json
import os
import sys
import time

import numba as nb
import numpy as np

import logic36_r110 as R
from logic36 import GP, P
from logic36_cluster import Board
from logic36_compare import HIT
from logic36_logic import read_layout, simulate
from logic36_module import run
from logic36_whole import at, counts, cull_table, start

C = 48                                                                      # 近い塊を探す升目の大きさ。Board（28）より大きくして、総当たりで調べる「大きい塊」を減らす


@nb.njit(cache=True)
def hs(x, y, z, M):
    return ((x * 73856093) ^ (y * 19349663) ^ (z * 83492791)) & M


@nb.njit(cache=True)
def cullmask(c, size, T, W):
    """logic36_whole.py の cull と同じ条件：c の行（塊の番号, 位置）ごとに、残すなら True"""
    out = np.ones(len(c), np.bool_)
    for i in range(len(c)):
        p = c[i, 1:]; z = size[c[i, 0]]
        if max(z[0], z[1], z[2]) <= 20:
            for k in range(len(T)):
                a, u, v, s = T[k, 0], T[k, 1], T[k, 2], T[k, 3]; q = T[k, 4:7]
                if p[u] >= q[u] - 2 and p[u] + z[u] <= q[u] + 8 and p[v] >= q[v] - 2 and p[v] + z[v] <= q[v] + 8:
                    x = (p[a] - q[a]) * s
                    if x < T[k, 7] or x > T[k, 8]:
                        out[i] = False; break
        for k in range(len(W)):
            if p[0] >= W[k, 0] and p[0] + z[0] <= W[k, 3] and p[1] >= W[k, 1] and p[1] + z[1] <= W[k, 4] and p[2] + z[2] <= W[k, 5]:
                out[i] = False
    return out


@nb.njit(cache=True)
def insert(c, flag, ID, POS, FL, NX, head, free, nf, big, nbig, size, w):
    """塊を盤面の表に入れる。戻り値：入れた場所、空きの数、大きい塊の数"""
    out = np.empty(len(c), np.int64); M = len(head) - 1
    for r in range(len(c)):
        nf -= 1; i = free[nf]; ID[i] = c[r, 0]; FL[i] = flag; out[r] = i
        for d in range(3):
            POS[i, d] = c[r, d + 1]
        z = size[ID[i]]
        if max(z[0], z[1], z[2]) + w <= C:
            h = hs(POS[i, 0] // C, POS[i, 1] // C, POS[i, 2] // C, M); NX[i] = head[h]; head[h] = i
        else:
            big[nbig] = i; nbig += 1
    return out, nf, nbig


@nb.njit(cache=True)
def find(c, ID, POS, FL, NX, head, big, nbig, size, w):
    """塊のある場所。なければ -1"""
    out = np.full(len(c), -1, np.int64); M = len(head) - 1
    for r in range(len(c)):
        z = size[c[r, 0]]; x, y, u = c[r, 1], c[r, 2], c[r, 3]
        if max(z[0], z[1], z[2]) + w <= C:
            i = head[hs(x // C, y // C, u // C, M)]
            while i >= 0 and not (ID[i] == c[r, 0] and POS[i, 0] == x and POS[i, 1] == y and POS[i, 2] == u):
                i = NX[i]
            out[r] = i
        else:
            for k in range(nbig):
                i = big[k]
                if ID[i] == c[r, 0] and POS[i, 0] == x and POS[i, 1] == y and POS[i, 2] == u:
                    out[r] = i
    return out


@nb.njit(cache=True)
def remove(slots, ID, POS, FL, NX, head, free, nf, big, nbig, size, w):
    M = len(head) - 1
    for i in slots:
        z = size[ID[i]]
        if max(z[0], z[1], z[2]) + w <= C:
            h = hs(POS[i, 0] // C, POS[i, 1] // C, POS[i, 2] // C, M)
            if head[h] == i:
                head[h] = NX[i]
            else:
                j = head[h]
                while NX[j] != i:
                    j = NX[j]
                NX[j] = NX[i]
        else:
            for k in range(nbig):
                if big[k] == i:
                    nbig -= 1; big[k] = big[nbig]; break
        FL[i] = 0; free[nf] = i; nf += 1
    return nf, nbig


@nb.njit(cache=True)
def close(i, j, ID, POS, size, cst, cnt, cells, ck, cv, w):
    """箱のすき間が w 以下で、セルどうしの座標の差も w + 1 以下のものがあるか（Board.near と同じ）。答えを表 ck・cv に覚える"""
    a, b = ID[i], ID[j]; sa, sb = size[a], size[b]; d0, d1, d2 = POS[j, 0] - POS[i, 0], POS[j, 1] - POS[i, 1], POS[j, 2] - POS[i, 2]
    if -d0 - sb[0] > w or d0 - sa[0] > w or -d1 - sb[1] > w or d1 - sa[1] > w or -d2 - sb[2] > w or d2 - sa[2] > w:
        return False
    M = len(ck) - 1; h = (a * 73856093 ^ b * 19349663 ^ d0 * 83492791 ^ d1 * 49979687 ^ d2 * 86028121) & M
    if cv[h] and ck[h, 0] == a and ck[h, 1] == b and ck[h, 2] == d0 and ck[h, 3] == d1 and ck[h, 4] == d2:
        return cv[h] == 2
    r = False
    for x in range(cst[a], cst[a] + cnt[a]):
        for y in range(cst[b], cst[b] + cnt[b]):
            if abs(cells[y, 0] + d0 - cells[x, 0]) <= w + 1 and abs(cells[y, 1] + d1 - cells[x, 1]) <= w + 1 and abs(cells[y, 2] + d2 - cells[x, 2]) <= w + 1:
                r = True; break
        if r:
            break
    ck[h, 0], ck[h, 1], ck[h, 2], ck[h, 3], ck[h, 4] = a, b, d0, d1, d2; cv[h] = 2 if r else 1      # 番地がぶつかったら上書き（答えは変わらない）
    return r


@nb.njit(cache=True)
def closure(seed, ID, POS, FL, NX, head, big, nbig, size, cst, cnt, cells, ck, cv, iq, w):
    """seed から、近い塊をたどって届く塊の全部 Q と、2 つの盤面（印 1：48 世代前、印 2：今）それぞれでの組の代表"""
    cap = 4 * len(seed) + 64; Q = np.empty(cap, np.int64); n = 0; M = len(head) - 1; ea = np.empty(cap, np.int64); eb = np.empty(cap, np.int64); ne = 0
    for i in seed:
        iq[i] = n; Q[n] = i; n += 1
    k = 0; cand = np.empty(len(ID), np.int64)
    while k < n:
        i = Q[k]; k += 1; z = size[ID[i]]; m = 0
        if max(z[0], z[1], z[2]) + w <= C:
            a, b, c = POS[i, 0] // C, POS[i, 1] // C, POS[i, 2] // C; l0, l1, l2, h0, h1, h2 = a - 1, b - 1, c - 1, a + 1, b + 1, c + 1
        else:
            l0, l1, l2 = (POS[i, 0] - C) // C, (POS[i, 1] - C) // C, (POS[i, 2] - C) // C; h0, h1, h2 = (POS[i, 0] + z[0] + w) // C, (POS[i, 1] + z[1] + w) // C, (POS[i, 2] + z[2] + w) // C
        if (h0 - l0 + 1) * (h1 - l1 + 1) * (h2 - l2 + 1) > len(ID):
            for j in range(len(ID)):
                if FL[j] and j != i:
                    cand[m] = j; m += 1
        else:
            for x in range(l0, h0 + 1):
                for y in range(l1, h1 + 1):
                    for u in range(l2, h2 + 1):
                        j = head[hs(x, y, u, M)]
                        while j >= 0:
                            if j != i and POS[j, 0] // C == x and POS[j, 1] // C == y and POS[j, 2] // C == u:
                                cand[m] = j; m += 1
                            j = NX[j]
            for v in range(nbig):
                if big[v] != i:
                    cand[m] = big[v]; m += 1
        for v in range(m):
            j = cand[v]
            if FL[i] & FL[j] and close(i, j, ID, POS, size, cst, cnt, cells, ck, cv, w):       # 同じ盤面に一緒にいるものだけ
                if iq[j] < 0:
                    if n == len(Q):
                        Q = np.concatenate((Q, np.empty_like(Q)))
                    iq[j] = n; Q[n] = j; n += 1
                if ne == len(ea):
                    ea = np.concatenate((ea, np.empty_like(ea))); eb = np.concatenate((eb, np.empty_like(eb)))
                ea[ne] = iq[i]; eb[ne] = iq[j]; ne += 1
    lab = np.empty((2, n), np.int64)
    for s in range(2):
        f = lab[s]
        for i in range(n):
            f[i] = i
        for e in range(ne):
            if FL[Q[ea[e]]] & FL[Q[eb[e]]] & (s + 1):
                a, b = ea[e], eb[e]
                while f[a] != a:
                    f[a] = f[f[a]]; a = f[a]
                while f[b] != b:
                    f[b] = f[f[b]]; b = f[b]
                if a != b:
                    f[max(a, b)] = min(a, b)
        for i in range(n):
            a = i
            while f[a] != a:
                a = f[a]
            f[i] = a
    for i in range(n):
        iq[Q[i]] = -1
    return Q[:n], lab


class Store:
    """1 つの時刻の塊の集まり。FL：1 = 48 世代前にだけいる、2 = 今だけいる、3 = 両方"""

    def __init__(self, c, tab, w, extra=0):
        cap = 1 << int(np.ceil(np.log2(2 * len(c) + 2 * extra + 1024))); self.cap = cap; self.ID = np.zeros(cap, np.int64); self.POS = np.zeros((cap, 3), np.int64); self.FL = np.zeros(cap, np.int64); self.NX = np.full(cap, -1, np.int64); self.head = np.full(2 * cap, -1, np.int64); self.free = np.arange(cap)[::-1].copy(); self.nf = cap; self.big = np.zeros(cap, np.int64); self.nbig = 0; self.w = w; self.put(c, 3, tab)

    def put(self, c, flag, size):
        s, self.nf, self.nbig = insert(c, flag, self.ID, self.POS, self.FL, self.NX, self.head, self.free, self.nf, self.big, self.nbig, size, self.w); return s

    def look(self, c, size):
        return find(c, self.ID, self.POS, self.FL, self.NX, self.head, self.big, self.nbig, size, self.w)

    def drop(self, s, size):
        self.nf, self.nbig = remove(s, self.ID, self.POS, self.FL, self.NX, self.head, self.free, self.nf, self.big, self.nbig, size, self.w)

    def rows(self, bit=2):
        s = np.flatnonzero(self.FL & bit); return np.c_[self.ID[s], self.POS[s]]


def diff(o, n):
    """2 つの塊の一覧の、片方にしかないもの (o だけ, n だけ)"""
    u = np.concatenate([o, n]); s = np.r_[np.zeros(len(o), bool), np.ones(len(n), bool)]; k = np.lexsort((s, u[:, 3], u[:, 2], u[:, 1], u[:, 0])); u, s = u[k], s[k]; e = (u[1:] == u[:-1]).all(1)
    assert not (e & (s[1:] == s[:-1])).any(), "同じ塊が 2 つある"
    m = np.ones(len(u), bool); m[1:][e] = False; m[:-1][e] = False; return u[m & ~s], u[m & s]


class Delta:
    """Board と同じ計算。Board の途中の盤面から作る。TW：cull の表。cull を呼んだ時だけ使う"""

    def __init__(self, b, TW=None, period=GP):
        assert period % b.n == 0; self.b, self.n, self.w, self.K = b, b.n, 2 * b.n, period // b.n; self.T, self.W = (np.zeros((0, 9), np.int64), np.zeros((0, 6), np.int64)) if TW is None else (np.asarray(TW[0], np.int64).reshape(-1, 9), np.asarray(TW[1], np.int64).reshape(-1, 6))
        self.ck = np.zeros((1 << 20, 5), np.int64); self.cv = np.zeros(1 << 20, np.int8); self.X = {}; self.nt = 0; self.cells_ = np.zeros((0, 3), np.int64); self.S = []; f = lambda: np.c_[b.id, b.pos]
        x = f()
        for _ in range(self.K):
            self.S.append(x); b.step(); b.table(); x = f()
        self.sync(); self.S = [Store(s, b.size, self.w) for s in self.S]; self.p = 0; self.t = b.t; self.iq = np.full(max(s.cap for s in self.S), -1, np.int64); self.D = None; self.change(0, *diff(self.S[0].rows(), x)); self.work = 0

    def cull(self):
        """今の盤面から、範囲の外の宇宙船を除く。48 世代前にもいたものは「48 世代前にだけいる」に変え、今だけのものは消す"""
        s = self.S[self.p]; k = np.flatnonzero(s.FL & 2); k = k[~cullmask(np.c_[s.ID[k], s.POS[k]], self.b.size, self.T, self.W)]; self.X[self.p] = np.c_[s.ID[k], s.POS[k]]; both, new = k[s.FL[k] == 3], k[s.FL[k] == 2]; s.FL[both] = 1; s.drop(new, self.b.size); r, a = self.D; self.D = (np.r_[r, both], a[~np.isin(a, new)])

    def sync(self):
        """塊の形の表を作り直す（新しい形が出た時だけ）"""
        b = self.b
        if self.nt < len(b.shape):
            self.cells_ = np.concatenate([self.cells_] + [s.astype(np.int64).reshape(-1, 3) for s in b.shape[self.nt:]]); self.nt = len(b.shape); b.table(); self.cst = np.cumsum(b.cnt) - b.cnt

    def change(self, p, old, new):
        """盤面 p から old を除いて new を入れる（印だけ付け、次の step のあとで実際に除く）"""
        s, z = self.S[p], self.b.size
        if len(new) > s.nf:
            s = self.S[p] = Store(s.rows(), z, self.w, len(new)); self.iq = np.full(max(x.cap for x in self.S), -1, np.int64)
        i = s.look(old, z); assert (i >= 0).all(), "除く塊が盤面にない"; assert (s.look(new, z) < 0).all(), "入れる塊が、もう盤面にある"
        s.FL[i] = 1; self.D = (i, s.put(new, 2, z))

    def outputs(self, Q, lab, bit):
        """盤面 bit の、Q の塊から 4 世代後に出る塊"""
        b, s = self.b, self.S[self.p]; m = np.flatnonzero(s.FL[Q] & bit)
        if not len(m):
            return np.zeros((0, 4), np.int64)
        i, p, l = s.ID[Q[m]], s.POS[Q[m]], lab[m]; k = np.bincount(l, minlength=len(Q))[l]; out = []; one = k == 1
        for x in np.unique(i[one][b.nn[i[one]] < 0]):
            b.next[x] = b.split(run(b.shape[x], self.n, 10**7)); self.new = True
        if self.new:
            self.sync(); b.table(); self.new = False
        j = i[one]
        if len(j):
            c = b.nn[j]; w = np.repeat(np.arange(len(j)), c); e = b.ch[np.arange(len(w)) - np.repeat(np.cumsum(c) - c, c) + b.st[j][w]]; out.append(np.c_[e[:, 0], p[one][w] + e[:, 1:]])
        if not one.all():
            i, p, l = i[~one], p[~one], l[~one]; o = np.lexsort((p[:, 2], p[:, 1], p[:, 0], i, l)); i, p, l = i[o], p[o], l[o]; h = np.r_[0, np.flatnonzero(np.diff(l)) + 1, len(l)]; q = p[h[:-1]]; rel = np.c_[i, p - np.repeat(q, np.diff(h), 0)]; h = h.tolist(); got = []
            for u in range(len(h) - 1):
                r = rel[h[u]:h[u + 1]]; key = r.tobytes(); v = b.group.get(key)
                if v is None:
                    v = b.group[key] = np.array(b.split(run(np.concatenate([b.shape[x[0]] + x[1:] for x in r]), self.n, 10**7)), np.int64).reshape(-1, 4)
                got.append(v)
            v = np.concatenate(got); v[:, 1:] += np.repeat(q, [len(x) for x in got], 0); out.append(v)
        self.sync(); return np.concatenate(out)

    def step(self):
        b, s, (r, a) = self.b, self.S[self.p], self.D; seed = np.r_[r, a]; q = (self.p + 1) % self.K; self.new = False; self.t += self.n; self.work += len(seed)
        if len(seed):
            Q, lab = closure(seed, s.ID, s.POS, s.FL, s.NX, s.head, s.big, s.nbig, b.size, self.cst, b.cnt, self.cells_, self.ck, self.cv, self.iq, self.w); d = diff(self.outputs(Q, lab[0], 1), self.outputs(Q, lab[1], 2)); s.drop(r, b.size); s.FL[a] = 3
        else:
            d = np.zeros((0, 4), np.int64), np.zeros((0, 4), np.int64)
        if q in self.X:                                                     # 盤面 q は、除いたあとのもの。差は、除く前の盤面からのものなので、除いた塊を戻してから入れかえる
            d = diff(d[0], np.concatenate([d[1], self.X.pop(q)]))
        self.p = q; self.change(q, *d)

    def rows(self):
        return self.S[self.p].rows()

    @property
    def id(self):
        return self.rows()[:, 0]

    @property
    def pos(self):
        return self.rows()[:, 1:]

    @property
    def ids(self):
        return self.b.ids

    def cells(self):
        x = self.rows(); c = self.b.cnt[x[:, 0]]; w = np.repeat(np.arange(len(x)), c); return self.cells_[np.arange(len(w)) - np.repeat(np.cumsum(c) - c, c) + self.cst[x[:, 0]][w]] + x[w, 1:]

    def population(self):
        return int(self.b.cnt[self.id].sum())

    def audit(self):
        """今の盤面の全部を Board.step で 1 回進め、差分だけの計算の次の盤面と、全部の塊を比べる。計算は 1 回進む"""
        x = self.rows(); b = self.b; b.id, b.pos, b.t = x[:, 0], x[:, 1:], self.t; b.step(); self.sync(); b.table(); y = np.c_[b.id, b.pos]; self.step(); o, n = diff(y, self.rows()); assert not len(o) and not len(n) and b.t == self.t, "全部の計算と違う"


def digest(c):
    """全部のセルの指紋（並べ替えて、番号の並びの SHA-256）"""
    c = c.astype(np.int64); assert np.abs(c).max() < 1 << 20; return hashlib.sha256(np.sort(((c[:, 0] + (1 << 20)) << 42) | ((c[:, 1] + (1 << 20)) << 21) | (c[:, 2] + (1 << 20))).tobytes()).hexdigest()[:16]


def compare_fast(o, D, n0, F, T, c, G):
    """logic36_compare.py の compare と同じ照合。セルの有無を、Python の set のかわりに、並べ替えた番号で調べる"""
    ix, S, al = simulate(D, n0, F, T); lo_ = c.min(0) - 200; dim = c.max(0) - lo_ + 200; code = lambda x: ((x[..., 0] - lo_[0]) * dim[1] + x[..., 1] - lo_[1]) * dim[2] + x[..., 2] - lo_[2]; K = np.sort(code(c)); ev = {n: [] for n in D["L"]}; bad, k, who, xs = {}, 0, [], []
    for a, ka, b, kb, m in D["kill"]:
        ev[a].append(ka); ev[b].append(kb)
    for n, l in D["L"].items():
        if n[0] in "LK" and "." in n or not ev[n]:
            continue
        pos = (T - l[1] - GP * S) / P; lo = G[n] + 4 if n != "START" else -10**9
        for j in np.flatnonzero((pos > lo) & (pos < max(ev[n]) + 4)):
            if min(abs(pos[j] - e - 1) for e in ev[n]) < 3.5 or n[:2] == "T." and HIT[0] - 1e-6 < pos[j] < HIT[1]:                # 衝突の途中は比べない
                continue
            x = at(l, S[j], T); who.append((n, j, float(pos[j]), len(x))); xs.append(x)
    x = np.concatenate(xs); y = code(x); inside = ((x >= lo_) & (x < lo_ + dim)).all(1); i = np.minimum(np.searchsorted(K, y), len(K) - 1); hit = np.r_[0, np.cumsum(inside & (K[i] == y))]; e = 0
    for n, j, p, z in who:
        h = int(hit[e + z] - hit[e]); e += z; k += 1; v = 1 if h == z else 0 if h < z / 2 else -1
        if v != int(al[ix[n], j]):
            bad.setdefault(n, []).append((int(S[j]), round(p, 1), int(al[ix[n], j]), v))
    return bad, k


if __name__ == "__main__":
    from logic36_compile import module
    from logic36_layout_proof import check, settle
    o, path, n0, F, out = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3].split(",")], int(sys.argv[4]), sys.argv[5]; R.init(o); D = settle(read_layout(path)); t0 = time.time(); B = np.array(module(o)[0].D["block"], np.int64); ck = out.replace(".json", "_now.npz"); FR = D["N"] * GP
    end, log = simulate(D, n0, F); print("論理の計算：終わりの数", end, [(f, r, op, c) for f, r, op, c, st, part in log if op], flush=True)
    if len(sys.argv) > 6:                                                   # 途中から再開する
        G = check(o, D)[2]; ev = {n: [] for n in D["L"]}
        for a, ka, c, kb, m in D["kill"]:
            ev[a].append(ka); ev[c].append(kb)
        T0 = int(min(D["L"][c][1] + P * kb + GP * m for a, ka, c, kb, m in D["kill"] if a == "START")) - 800; z = np.load(sys.argv[6]); b = Board(); b.t = int(z["t"]); b.add(z["c"].astype(np.int64)); hist = [(int(a), [int(x) for x in v]) for a, v in zip(z["ht"], z["hc"])]; prev = hist[-1][1]; print("再開 世代", b.t - T0, hist, flush=True); assert (b.t - T0) % 400 == 0
    else:
        b, T0, G, ev = start(o, D, dict(zip(sorted(D["regs"]), n0))); hist, prev = [], None; np.save(out.replace(".json", "_start.npy"), b.cells())
    g0 = b.t - T0; CT = cull_table(o, D, G, ev); print("列", len(D["L"]), "銃", len(G), "はじめのセル", b.population(), "塊", len(b.id), "1 コマ", FR, "世代", round(time.time() - t0), "秒", flush=True)

    def agree(b):
        bad, k = compare_fast(o, D, n0, F, b.t, b.cells(), G)
        if bad:
            raise RuntimeError(f"世代 {b.t - T0}：論理の予想と違う {({n: v[:2] for n, v in bad.items()})}")
        return k

    def save(b):
        """書きかけのファイルを見張りが読まないよう、別の名前で書いてから置きかえる"""
        np.savez_compressed(ck + ".tmp.npz", t=b.t, c=b.cells().astype(np.int32), ht=[a for a, _ in hist], hc=[v for _, v in hist], n=tot); os.replace(ck + ".tmp.npz", ck)
        json.dump(dict(layout=path, start=n0, T0=T0, first=g0, gens=int(b.t - T0), counts=hist, logic=end, cells=b.population(), compared=tot, mismatches=0), open(out + ".tmp", "w")); os.replace(out + ".tmp", out)
    print("はじめの形の照合 ★ 一致", agree(b), "隻", flush=True); tot = int(z["n"]) if len(sys.argv) > 6 and "n" in z else int(os.environ.get("COMPARED", 0)); d = Delta(b, CT); print("48 世代ぶんの盤面の用意", round(time.time() - t0), "秒", flush=True)
    while d.t < T0 + FR * F:
        d.step(); g = d.t - T0
        if g % 400 == 0:
            d.cull(); c = counts(d, D, B)
            if None not in c and c != prev:
                prev = c; hist.append((int(g), c)); print("★ 数", c, "世代", g, "コマ", round(g / FR, 2), round(time.time() - t0), "秒", flush=True)
        if g % 9600 == 0:
            tot += agree(d); print('照合', tot, '隻 ★ 一致', '世代', g, 'セル', d.population(), '指紋', digest(d.cells()), '違う塊', d.work // 2400, round(time.time() - t0), '秒', flush=True); d.work = 0
            if g % 48000 == 0:                                              # 全部の塊を普通に 1 回進めたものとも比べる（計算は 4 世代進むので、保存はその前）
                save(d); m = len(d.id); d.audit(); print("全部の計算と ★ 一致", "世代", g, "塊", m, "形", len(d.b.shape), "組", len(d.b.group), "数", counts(d, D, B), round(time.time() - t0), "秒", flush=True)
