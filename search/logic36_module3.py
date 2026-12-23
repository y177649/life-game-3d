"""3,6/5：±1 の部品で、ずらす列 9 本を信号線 3 本でまとめて開閉する（docs/DESIGN_COUNTER.md の module3）。
ずらす列はどの枠にも宇宙船が来る（銃の列と同じ）。信号線は線と平行に -z へ下り、空きの枠に当たるずらす列の宇宙船だけが線に届く。
usage: python -X utf8 logic36_module3.py DIR 種,種,…      （種が負なら runs/logic_3-6-5_module3.json の保存した置き方）"""
import collections
import itertools
import json
import os
import pickle
import sys
import time
from multiprocessing import Pool

import numpy as np

import logic36_module2 as M2
import logic36_r110 as R
from logic36 import P, Z
from logic36_circuit import SH, V
from logic36_module import LAT, trees

NZ = (0, 0, -1); X, Y = (1, 0, 0), (0, 1, 0); GROUPS = {0: (((0, 3), Y), ((0, None), X), ((1, None), X))}


CLEAN = {3: 55, 4: 55, 9: 125, 12: 70}                                      # ずらす衝突の後始末にかかる世代数の上限（実測は 45、43、71〜112、25〜59）+ 余裕
PASS = {}


def passes(t, q, d, a, p):
    """線の宇宙船 (Z, t, q) と、横切る宇宙船 (d, a, p) が、どちらも無傷ですれ違うか（1 対 1 で実際に計算する）"""
    m = int(q[2]) // 15; t, z = t - P * m, int(q[2]) - 15 * m; a, pz = a - P * m, int(p[2]) - 15 * m; m = pz // 15; h = (t % P, z, d, a - t + t % P, int(p[0] - q[0]), int(p[1] - q[1]), pz)
    if h not in PASS:
        T = int(t + (pz - z) / .75); A, B = (lambda x: SH[Z].at(x - t) + V(0, 0, z)), (lambda x: SH[d].at(x - a) + V(h[4], h[5], pz)); PASS[h] = M2.same(M2.run(np.concatenate([A(T - 100), B(T - 100)]), 200), np.concatenate([A(T + 100), B(T + 100)]))
    return PASS[h]


class Lay:
    """組 D の置き方。ln[(l, 級)] = 線 (τ, q)、grp = [(線, 向き, 級の一覧)]、X[(l, 級)] = ずらす列 (向き, τ, q)、f[(l, 級)] = 信号線の枠 - ずらす列の枠、W[g] = 信号線 (τ, q)"""

    def __init__(self, D, dt, lib):
        self.D, self.lib = D, lib; self.lane = [(0, V(0, 0, D["guns"][0])), (int(dt), LAT[1] + V(0, 0, D["guns"][1]))]; self.tr = [trees(D["classes"][l], D["guns"][l]) for l in (0, 1)]; self.ln = {}
        for l in (0, 1):
            self.ln[l, D["guns"][l]] = self.lane[l]
            for v, p in self.tr[l].items():                                 # 浅い順
                if p:
                    t, q = self.ln[l, p[0]]; w = lib[str(p[1])][0][5]; self.ln[l, v] = (t + w[0], q + V(*w[1:]))
        self.X, self.f, self.W, self.k = {}, {}, {}, {}

    def path(self, l, c):
        o = []
        while self.tr[l][c]:
            o.append(c); c = self.tr[l][c][0]
        return o[::-1]

    def ships(self, ops, s0, N, gap):
        """ops（+1、-1、0 は何もしない）を N 枠ずつのコマで行うときの、線ごとの宇宙船 [(枠, 級か None（いけにえ）)] と、最後の到着の時刻"""
        A = {0: [], 1: []}; T = 0
        for i, o in enumerate(ops):
            last = -1e9; b = s0 + N * i
            for l, c in self.D["plus" if o > 0 else "minus"] if o else []:
                t, q = self.ln[l, c]; s = b; used = {x[0] for x in A[l]}; four = any(self.tr[l][v][1] == 4 for v in self.path(l, c)); arr = lambda s: t + 48 * s - q[2] * 4 / 3
                while arr(s) < last + gap or s in used or (four and s + 1 in used):
                    s += 1
                last = arr(s); A[l].append((s, c))
                if four:
                    A[l].append((s + 1, None))
            T = max(T, last)
        return A, T

    def late(self, l, c):
        """線 l の級 c の宇宙船が、同じ枠・同じ高さの基準（0 の線）より何世代遅れて来るか"""
        t, q = self.ln[l, c]; return t - q[2] * 4 / 3

    def gaps(self, A, g, near=44):
        """信号線 g の空きの枠。空きを通るずらす列の宇宙船が、狙っていない線の宇宙船と near 世代以内にすれ違うなら None。
        +4 をずらした線は約 23 世代遅れるので、枠の番号だけでなく時刻の差で見る。まだ決まっていない高さは、いちばん上（0）とみなす"""
        l, _, vs = self.grp[g]; on = {s + self.f[l, v] for s, c in A[l] if c is not None for v in self.path(l, c) if v in vs}; g0 = self.D["guns"][l]
        for i, (s, c) in enumerate(A[l]):
            p = self.path(l, c) if c is not None else []; end = None if c is not None else next(self.k.get((l, v), 0) for v in self.path(l, A[l][i - 1][1]) if self.tr[l][v][1] == 4)
            for v in vs:
                k = self.k[l, v]; f = self.f[l, v]
                if end is not None and k > end:                             # いけにえは、+4 のずらす列の少し下で消えている
                    continue
                if v in p and (s + f not in on or any(s + j + f in on for j in (1, 2, 3) if 48 * j < CLEAN[self.tr[l][v][1]])):
                    return None                                            # ずらす衝突の後始末が終わる前に、次の宇宙船が同じ場所を通る
                w = ([g0] + [x for x in p if self.k.get((l, x), 0) < k])[-1]; d = self.late(l, self.tr[l][v][0]) - self.late(l, w)
                if any(s + j + f in on and not (j == 0 and v in p) and abs(48 * j + d) < near for j in (-2, -1, 0, 1, 2)):
                    return None
        return on


def common(L, l, d, vs):
    """信号線の候補：正規化した線 → 級ごとの [(ずらす列の置き方, k mod 6, τ の商)]"""
    LK = np.array(R.LK(NZ, d))[:, :4]; per = []
    for v in vs:
        u, sh = L.tr[l][v]; t0, q0 = L.ln[l, u]; m = collections.defaultdict(list)
        for bi, b in enumerate(L.lib[str(sh)]):
            if tuple(b[0]) != d or (d == X and l == 0 and q0[1] + b[3] > 1):   # 線 0 のずらす列が y = 3 だと、素通りした宇宙船が線 1 の宇宙船にかする
                continue
            for k in range(6):
                t = t0 + b[1] + P * k - LK[:, 0]; q = q0 + V(b[2], b[3], b[4] + 15 * k) - LK[:, 1:4]; e = (-q[:, 2]) // 15; t = t - P * e; z = q[:, 2] + 15 * e
                for a, c, x, y, zz in zip((t % 48).tolist(), (t // 48).tolist(), q[:, 0].tolist(), q[:, 1].tolist(), z.tolist()):
                    m[a, x, y, zz].append((bi, k, c))
        per.append(m)
    return {r: [m[r] for m in per] for r in set.intersection(*(set(m) for m in per))}


def solve(L, rng, N, gap, tries=4000, kmin=-150):
    """高さ k、信号線、枠を同時に満たす置き方。見つかれば L に書いて True"""
    L.grp = []
    for l in (0, 1):
        vs = [v for v, p in L.tr[l].items() if p]; one = [v for v in vs if l == 0 and v == 3]
        if one:
            L.grp.append((l, Y, one)); vs = [v for v in vs if v not in one]
        L.grp.append((l, X, vs))
    side = lambda l, d, r: d != X or (r[2] <= -6 if l == 0 else r[2] >= 16)      # +x へ進むずらす列（y = 0 と 10 の付近）が、もう一方の線の信号線にかからない側だけ
    C = [{r: v for r, v in common(L, l, d, vs).items() if side(l, d, r)} for l, d, vs in L.grp]; n = collections.Counter(); n["共通の信号線"] = 0
    if not all(C):
        return n, False
    keys = [sorted(c) for c in C]; tests = [L.ships(o, 0, N, gap)[0] for o in ((1,), (-1,), (1, 1), (1, -1), (-1, 1), (-1, -1))]; seqk = {}
    for _ in range(tries):
        taken = set(seqk.values()); ok = True
        for g, (l, d, vs) in enumerate(L.grp):                                # 組ごとに解いて、すべての列の高さを 2 以上離す
            for _ in range(400):
                n["置き方"] += 1; r = keys[g][rng.integers(len(keys[g]))]; ch = [o[rng.integers(len(o))] for o in C[g][r]]; ks = [int(k + 6 * rng.integers(kmin // 6, -1)) for _, k, _ in ch]; K = dict(zip(vs, ks))
                if any(abs(a - b) < 2 for a, b in itertools.combinations(ks, 2)) or any(abs(a - b) < 2 for a in ks for h in L.k if h[0] != l or h[1] not in vs for b in [L.k[h]]):
                    n["高さが近い"] += 1; continue
                kk = {**{h[1]: b for h, b in L.k.items() if h[0] == l}, **K}
                if any(L.tr[l][v][0] in kk and v in kk and kk[L.tr[l][v][0]] > kk[v] - 3 for v in kk):
                    n["順番が逆"] += 1; continue
                for v, k, (bi, kr, c) in zip(vs, ks, ch):
                    b = L.lib[str(L.tr[l][v][1])][bi]; t, q = L.ln[l, L.tr[l][v][0]]; L.X[l, v] = (d, t + b[1] + P * k, q + V(b[2], b[3], b[4] + 15 * k)); L.k[l, v] = k; L.f[l, v] = c + (k - kr) // 6 * 5
                L.W[g] = (r[0], V(*r[1:]))
                if all(L.gaps(A, g) is not None for A in tests):
                    break
                for v in vs:
                    del L.k[l, v]
                n["余計に当たる"] += 1
            else:
                ok = False; break
        if ok and all(L.gaps(A, g) is not None for A in tests for g in range(len(L.grp))) and all(cross_ok(L, A) for A in tests):   # 全部の高さが決まってから、もう一度見る
            return n, True
        L.k.clear()
    return n, False


def cross_ok(L, A):
    """線 m のずらす列を通る宇宙船が、もう一方の線 l の宇宙船（いけにえも）と無傷ですれ違うか"""
    for g, (m, d, vs) in enumerate(L.grp):
        on = L.gaps(A, g); l = 1 - m; g0 = L.D["guns"][l]
        if on is None:
            return False
        for i, (s, c) in enumerate(A[l]):
            p = L.path(l, c) if c is not None else []; end = None if c is not None else next(L.k[l, v] for v in L.path(l, A[l][i - 1][1]) if L.tr[l][v][1] == 4)
            for v in vs:
                k = L.k[m, v]
                if end is not None and k > end:
                    continue
                w = ([g0] + [x for x in p if L.k[l, x] < k])[-1]; e = L.late(m, L.tr[m][v][0]) - L.late(l, w); _, a, q = L.X[m, v]; t, r = L.ln[l, w]
                for j in range(-3, 4):
                    if abs(48 * j + e) < 60 and s + j + L.f[m, v] in on and d == X and not passes(t, r, d, a + 48 * j, q):
                        return False
    return True


def save(L, **kw):
    return dict(X=[[l, v, list(d), int(t), q.tolist()] for (l, v), (d, t, q) in L.X.items()], k=[[l, v, int(k)] for (l, v), k in L.k.items()], f=[[l, v, int(f)] for (l, v), f in L.f.items()], W=[[int(t), q.tolist()] for t, q in L.W.values()], grp=[[l, list(d), vs] for l, d, vs in L.grp], **kw)


def load(D, lib, r):
    """runs/logic_3-6-5_module3.json の 1 件から置き方を作り直す"""
    L = Lay(D[r["module"]], r["dt"], lib); L.X = {(l, v): (tuple(d), t, V(*q)) for l, v, d, t, q in r["X"]}; L.k = {(l, v): k for l, v, k in r["k"]}; L.f = {(l, v): f for l, v, f in r["f"]}
    L.W = {g: (t, V(*q)) for g, (t, q) in enumerate(r["W"])}; L.grp = [(l, tuple(d), vs) for l, d, vs in r["grp"]]; return L


def out_wire(L, g, j):
    """信号線 g を、ずらす列の上流へ 15j マス動かす（ずらす列と一緒に動くので、当たり方は同じ）"""
    d = L.grp[g][1]; t, q = L.W[g]; return t - P * j, q - 15 * j * V(*d)


def streams(L, ops, N, gap, s0, J=(6, 6, 9), margin=30):
    """盤面に入れる宇宙船 [(向き, τ, q, 入れる時刻)]：ずらす列は全部の枠、信号線は空き以外の枠"""
    A, T = L.ships(ops, s0, N, gap); S = []; lo, hi = s0 - 12, s0 + N * len(ops) + margin; top = 15 * max(L.k.values()) + 90
    for g, (l, d, vs) in enumerate(L.grp):
        on = L.gaps(A, g); assert on is not None; t, q = out_wire(L, g, J[g]); fs = [L.f[l, v] for v in vs]
        for s in range(lo + min(fs), hi + max(fs)):
            if s not in on:
                S.append((NZ, t + 48 * s, q, int(t + 48 * s - (top - q[2]) / .75)))
        for v in vs:
            o, a, p = L.X[l, v]; S += [(o, a + 48 * s, p, int(a + 48 * s - (15 * J[g] + 60) / .75)) for s in range(lo, hi)]
    return A, T, [(d, t, q, a // 40 * 40) for d, t, q, a in S]                    # 入れる時刻を 40 世代ごとにまとめる（速くするため。少し早く入れるだけ）


def direct(L, ops, N, gap, cap=80000):
    """線の宇宙船を直接置き、信号線とずらす列で ±1 を行う。戻り値：正しいか、残ったもの"""
    A, T, S = streams(L, ops, N, gap, 0); S = list(S); zlo = 15 * min(L.k.values()) - 120; B = np.array(L.D["block"], np.int64)
    for l in (0, 1):
        t, q = L.lane[l]; S += [(Z, t + 48 * s, q, int(t + 48 * s - (q[2] - zlo) / .75) // 40 * 40) for s, _ in A[l]]
    for g, (l, _, vs) in enumerate(L.grp):                                  # 空きの枠を素通りするずらす列の宇宙船が、全部通り過ぎるまで待つ
        T = max([T] + [L.X[l, v][1] + 48 * (w - L.f[l, v]) for w in L.gaps(A, g) for v in vs])
    T0 = min(x[3] for x in S) - 1; e = M2.play([B], S, int(T + 500 - T0), T0, cap=cap, zb=zlo - 60)
    if e is None:
        return None, 0
    w = e[(np.abs(e[:, :2] - [0, 5]).max(1) < 45) & (e[:, 2] > zlo)]; want = B + [0, 0, 15 * sum(ops)]; return set(map(tuple, w.tolist())) == set(map(tuple, want.tolist())), len(w)


def far_gates(L, rng, k):
    """線 l の使わない枠を z = 15k[l] で消す門の列 (向き, τ, q)。もう一方の線から離れた側（y <= 1 と y >= 9）を通るもの"""
    G = []
    for l in (0, 1):
        t, q = L.lane[l]; c = [(d, r) for d in (X, (-1, 0, 0)) for r in R.LK(d, Z).tolist() if (q[1] - r[2] <= 1 if l == 0 else q[1] - r[2] >= 9)]; d, r = c[rng.integers(len(c))]
        G.append((d, int(t + P * k[l] - r[0]), q + V(0, 0, 15 * k[l]) - V(*r[1:4])))
    return G


def module_gates(path="runs/logic_3-6-5_module_gates.json"):
    """カウンターの部品で使う門の列 2 本。使い終わった信号線 W1・W2 とまじわる所も、検査に合格した種類の衝突になるように選んだもの（前の宇宙船の影響が残らない。RESEARCH_LOG 52 節）"""
    g = json.load(open(path)); return [(tuple(g[k][0]), g[k][1], np.array(g[k][2], np.int64)) for k in ("A0", "A1")]


def real(L, ops, N, gap, kb, jg, G, J=(6, 6, 9)):
    """線の銃 2 台とずらす列の銃 9 台が本物の盤面。信号線 3 本と門の列 2 本の宇宙船だけを、決まった枠に置く。
    kb：線 1 の銃の高さ（線 0 の銃が KA のとき）、jg[(l, 級)]：ずらす列の銃を線から何 15 マス離すか、G：門の列。戻り値：最初のセル、あとから入れる宇宙船、始まりと終わりの時刻"""
    A, T = L.ships(ops, 0, N, gap); low = min(L.k.values()); dk = low - 14 - M2.KA; K = []; S = []; end = N * len(ops) + 30
    T0 = int(min([L.lane[l][0] + P * (kz + dk) - 200 for l, kz in ((0, M2.KA), (1, kb))] + [t - P * jg[h] - 200 for h, (d, t, q) in L.X.items()]))
    for l, kz in ((0, M2.KA), (1, kb)):                                     # 時刻 T0 を 0 とみなして銃を置く
        t, q = L.lane[l]; c, s0 = R.place((Z, t + P * (kz + dk) - T0, q + V(0, 0, 15 * (kz + dk))), 0); K.append(c); on = {s for s, _ in A[l]}; assert s0 <= 0
        d, a, p = G[l]; S += [(d, a + 48 * s, p, int(a + 48 * s - M2.FAR / .75) // 40 * 40) for s in range(s0, end) if s not in on]
    top = 15 * max(L.k.values()) + 90
    for g, (l, d, vs) in enumerate(L.grp):
        on = L.gaps(A, g); assert on is not None; first = []
        for v in vs:
            _, a, p = L.X[l, v]; j = jg[l, v]; c, s0 = R.place((d, a - P * j - T0, p - 15 * j * V(*d)), 0); K.append(c); first.append(s0 + L.f[l, v]); assert s0 <= 0
        t, q = out_wire(L, g, J[g]); S += [(NZ, t + 48 * s, q, int(t + 48 * s - (top - q[2]) / .75) // 40 * 40) for s in range(min(first) - 1, end + max(L.f[l, v] for v in vs)) if s not in on]
        T = max([T] + [L.X[l, v][1] + 48 * (w - L.f[l, v]) for w in on for v in vs])
    return K, S, T0, int(T) + 500


def judge(L, e, ops, zlo):
    """線のまわり（横 45 マス以内、ずらす列より上）に、動いた静物だけがあるか"""
    B = np.array(L.D["block"], np.int64); w = e[(np.abs(e[:, :2] - [0, 5]).max(1) < 45) & (e[:, 2] > zlo)]; return M2.same(w, B + [0, 0, 15 * sum(ops)]), len(w)


def setup(o):
    R.init(o); return json.load(open(os.path.join(o, "module_words.json"))), json.load(open(os.path.join(o, "shiftlib.json")))


def job(a):
    """a = (DIR, 種, ops)。種が負なら、保存した置き方の (-種 - 1) 番目"""
    o, seed, ops = a; t0 = time.time(); D, lib = setup(o)
    if seed < 0:
        L = load(D, lib, json.load(open("runs/logic_3-6-5_module3.json"))[-seed - 1])
    else:
        L = Lay(D[0], 12, lib)
        if not solve(L, np.random.default_rng(seed), 160, 144, tries=200)[1]:
            return seed, ops, "置き方なし", 0
    low = min(L.k.values()); G = far_gates(L, np.random.default_rng(0), (low - 4, low - 7)); K, S, T0, T1 = real(L, ops, 160, 144, -75, {h: 12 for h in L.X}, G)
    e = M2.play(K + [np.array(L.D["block"], np.int64)], S, T1 - T0, T0, cap=150000, zb=15 * (low - 34) - 60, out=320)
    return seed, ops, "増えすぎ" if e is None else judge(L, e, ops, 15 * low - 30), round(time.time() - t0)


if __name__ == "__main__":
    o = sys.argv[1]; seeds = [int(x) for x in sys.argv[2].split(",")]; J = [(o, s, ops) for ops in ((-1,), (1,), (1, -1, -1, 1, 1)) for s in seeds]
    with Pool(int(os.environ.get("NP", 6))) as p:
        for r in p.imap_unordered(job, J):
            print("置き方", r[0], "計算", r[1], "結果", r[2], f"{r[3]} 秒", flush=True)
