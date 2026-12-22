"""3,6/5 で、カウンターの数を 0 まで減らして自動で止まる機械を組み、端のない空間で動かす。

合図は 3 隻 1 組（枠 0, a, b）。銃の列は、前の列に消されると反転する（NOT）。
  T (+x) : 数 0 の位置を横切る。静物があれば 3 隻とも食べられて消える（＝停止）。なければ通り抜ける
  G1(+y) G2(-x) G3(-y) : T に戻る輪（N 枠で一周）
  b2(-z) b3(-x) b4(-y) b5(-x) : G1 から下へ回し、縦の列 S(+z) の門になる（合図のある枠だけ S が通る）
  A (-z) : T の反転。X1 と X3(-x) をくり抜き、合図と同じ 3 隻にする
  S (+z) : 3 隻のうち 1 隻目は X1 に当たって級が +3、3 隻目は X3 に当たって +9 ずれる。この 3 隻で静物が 15 マス下がる（-1）

usage: python -X utf8 logic36_machine.py DIR [n]
"""
import json
import os
import pickle
import sys
import time

import numba as nb
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from logic36 import GP, NBK, P, X, Z, canon, key, unkey
from logic36_circuit import DD, OR, SH, V, gunlib, links, orient_off

NX, NY, NZ, PY = (-1, 0, 0), (0, -1, 0), (0, 0, -1), (0, 1, 0)
TAB = {canon(f): (d, i, f.min(0)) for d in DD for i, f in enumerate(SH[d].frames)}
NB27 = np.concatenate([NBK, [0]]).astype(np.int64)


# ---------- 速い計算 ----------
@nb.njit(cache=True)
def _run(k, n, nbk, M):
    """開番地の表で、端のない空間を n 世代（M+1 は 2 のべき。はじめの大きさの目安）。
    表が 7/8 まで埋まったら、2 倍に広げてその世代をやり直す（埋まりきると、空きを探す輪が終わらなくなるため）"""
    while len(k) >= M:
        M = 2 * M + 1
    hk = np.zeros(M + 1, np.int64); hc = np.zeros(M + 1, np.int32); us = np.empty(M + 1, np.int32); cur = np.empty(M + 1, np.int64)
    m = len(k); cur[:m] = k; g = 0
    while g < n:
        u = 0; lim = M - (M >> 3); full = False
        for i in range(m):
            for j in range(27):
                q = cur[i] + nbk[j]; h = (((q >> 3) * np.int64(-7046029254386353131) >> 40 << 3) | (q & 7)) & M
                while hk[h] != 0 and hk[h] != q:
                    h = (h + 1) & M
                if hk[h] == 0:
                    hk[h] = q; us[u] = h; u += 1
                hc[h] += 1 if j < 26 else 64
            if u + 27 > lim:
                full = True; break
        if full:
            if M >= (1 << 26) - 1:
                raise MemoryError("cells do not fit in the largest table")
            old = cur[:m].copy(); M = 2 * M + 1
            hk = np.zeros(M + 1, np.int64); hc = np.zeros(M + 1, np.int32); us = np.empty(M + 1, np.int32); cur = np.empty(M + 1, np.int64)
            cur[:m] = old; continue
        m = 0; g += 1
        for i in range(u):
            h = us[i]; c = hc[h]
            if c == 5 or c == 67 or c == 70:
                cur[m] = hk[h]; m += 1
            hk[h] = 0; hc[h] = 0
    return cur[:m].copy()


def fast(k, n):
    return _run(k, n, NB27, (1 << int(np.ceil(np.log2(len(k) * 20 + 8192)))) - 1)


# ---------- 列の計算 ----------
def add(l, k, L, d):
    """列 l が 15k マス先で消す相手の列（同じ枠どうしが当たる）"""
    return d, int(l[1] + P * k + L[0]), l[2] + 15 * k * V(*l[0]) + L[1:4]


def nl(d, tau, q):
    """標準の表し方：進む向きの座標を 0〜14、時刻を mod 48"""
    j = int(np.dot(q, d)) // 15
    return (int(tau - P * j) % GP, *(int(v) for v in q - 15 * j * V(*d)))


def shifts(o, want):
    """縦の列 +z の級を want だけずらし、自分は消える -x の信号：(信号 - 縦の列) の差"""
    out = []
    for oi, d, oth, ns, nst, r in json.load(open(os.path.join(o, "shift.json"))):
        if d != want or oth or ns != 1 or nst:
            continue
        ph, p = r[0][0], V(*r[0][1:4])
        for m in OR:
            c, s = (X, Z) if oi == 0 else (Z, X)
            if tuple(m @ V(*c)) == Z and tuple(m @ V(*s)) == NX:
                lx, lz = V(0, *orient_off(m, X)), V(-ph, *(m @ p + orient_off(m, Z))); out.append((lx - lz) if oi else (lz - lx))
    return np.unique(np.array(out), axis=0)


def design(o, seed=1):
    kl = json.load(open(os.path.join(o, "kills.json"))); rng = np.random.default_rng(seed)
    J = json.load(open(os.path.join(o, "counter.json"))); obj = V(*J["object"]); z0 = next(z for z in J["zero"] if z[1] == [0, 1, 0])
    s0 = np.ascontiguousarray(np.array(z0[2], np.int64)[:, [1, 0, 2]]); d, ph, mn = TAB[canon(s0)]; assert d == X
    T = (X, -ph, s0.min(0) - mn); M = json.load(open(os.path.join(o, "morph.json")))["shapes"]
    S = None
    for s, b in json.load(open(os.path.join(o, "lanes4_0.json"))):
        if sorted(map(tuple, M[s[0]])) == sorted(map(tuple, obj.tolist())) and s[3] == 0 and b.get("-1") == [9, 6, 0]:
            S = (Z, 0, V(-s[1], -s[2], 6))
    print("T", T, "S", S, flush=True)
    lk = lambda a, b: links(kl, a, b)[:, :4]
    R1, R3, LA, LT = shifts(o, 3), shifts(o, 9), lk(NZ, NX), lk(X, NZ); print("ずらし方", len(R1), len(R3), flush=True)
    # A の候補：X1・X3 のどちらも消せて、T に消されるもの
    qa = {}
    for L in LT:
        for k in range(14, 44):
            n = nl(NZ, *add(T, k, L, NZ)[1:]); qa.setdefault(n[1:], []).append((n[0], k, L))
    def cand(R, js):
        out = {}
        for r in R:
            for j in js:                                                  # S の上の z = 15j で当たる
                Xl = (NX, int(S[1] + P * j + r[0]), S[2] + 15 * j * V(*Z) + r[1:4])
                for L in LA:
                    for k in range(-44, -12):                             # A の位置（X の上で 15k マス手前）
                        n = nl(NZ, Xl[1] + P * k - L[0], Xl[2] + 15 * k * V(*NX) - L[1:4])
                        if n[1:] in qa:
                            out.setdefault(n, []).append((Xl, k, L, j))
        return out
    c1, c3 = cand(R1, range(-16, -4)), cand(R3, range(-16, -4)); sols = []
    for n in set(c1) & set(c3):
        for x1 in c1[n][:6]:
            for x3 in c3[n][:6]:
                if abs(x1[3] - x3[3]) >= 7:
                    sols += [(n, x1, x3, t) for t in qa[n[1:]]]
    print("A・X1・X3 の組", len(sols), flush=True); rng.shuffle(sols)
    LB = [lk(a, b) for a, b in ((X, PY), (PY, NZ), (NZ, NX), (NX, NY), (NY, NX), (NX, Z))]; ring = [lk(a, b) for a, b in ((PY, NX), (NX, NY), (NY, X))]
    for n, x1, x3, (tau, kT, L) in sols[:3000]:
        A = add(T, kT, L, NZ); dS = (tau - n[0]) % GP; S1 = (Z, S[1] + dS, S[2]); f, kA, Xs = {}, {}, {}      # S の時刻（mod 48）
        for nm, (Xl, k, LL, j) in (("X1", x1), ("X3", x3)):
            req = (NX, Xl[1] + dS, Xl[2]); a = add(A, 0, LL, NX); kA[nm] = int(a[2][2] - req[2][2]) // 15; a = add(A, kA[nm], LL, NX)
            dx = int(req[2][0] - a[2][0]); assert dx % 15 == 0 and np.array_equal(a[2][1:], req[2][1:]), (a, req)
            g = a[1] + P * (-dx // 15) - req[1]; assert g % GP == 0; f[nm] = g // GP; Xs[nm] = a
        want = {e: ab for e in range(-40, 80) for ab in [slots(e - f["X1"], e - f["X3"])] if ab}         # S の枠のずれ e ごとの、使える 3 隻の枠
        r = chain(T, S1, kT, LB, rng, want) if want else None
        if not r:
            continue
        lines, ks, e = r; lines.update(Xs); lines["A"] = A; ks.update(kT=kT, j1=x1[3], j3=x3[3], kA_X1=kA["X1"], kA_X3=kA["X3"]); print("門の鎖", ks, "枠のずれ", e, f, "合図", want[e], flush=True)
        yield obj, T, lines, ks, want[e], ring, rng


def slots(t1, t3):
    """S の枠 s には X1 の枠 s+t1、X3 の枠 s+t3 が当たる。1 隻目だけ X1、3 隻目だけ X3 になる枠 (0, a, b)"""
    for b in range(6, 16):
        for a in range(3, b - 2):
            u = (0, a, b)
            if [s for s in u if s + t1 in u] == [0] and [s for s in u if s + t3 in u] == [b] and min(abs(s + t - v) for s in u for t in (t1, t3) for v in u if s + t != v) >= 2:
                return u
    return None


def chain(T, S, kT, LB, rng, want):
    for _ in range(3):
        ii = [rng.integers(len(L), size=500000) for L in LB]; tot = sum(L[i] for L, i in zip(LB, ii))
        dx, dy, dz = (S[2][c] - T[2][c] - tot[:, c + 1] for c in range(3)); dt = S[1] - T[1] - tot[:, 0]
        for e in np.nonzero((dx % 15 == 0) & (dy % 15 == 0) & (dz % 15 == 0) & (dt % 4 == 0))[0]:
            ax, ay, az, at = (int(v[e]) for v in (dx // 15, dy // 15, dz // 15, dt))
            for k3 in range(21, 30):
                m = -k3 - az                                             # S の上の門の場所
                if m > -20:
                    continue
                for k6 in (4, 5):
                    for k1 in range(6, 40):
                        k4 = k1 - k6 - ax
                        if k4 < 6 or abs(k1 - kT) < 4 or kT < k6 + 10:
                            continue
                        for k2 in range(6, 24):
                            k5 = k2 - ay; w = P * (k1 + k2 + k3 + k4 + k5 + k6 - m) - at
                            if k5 >= 4 and w % GP == 0 and w // GP in want:
                                ln = {"T": T}; pr = T
                                for nm, L, i, k, dd in zip(("G1", "b2", "b3", "b4", "b5", "S"), LB, ii, (k1, k2, k3, k4, k5, k6), (PY, NZ, NX, NY, NX, Z)):
                                    pr = add(pr, k, L[i[e]], dd); ln[nm] = pr
                                return ln, dict(k1=k1, k2=k2, k3=k3, k4=k4, k5=k5, k6=k6), w // GP
    return None


def close(T, G1, ks, ring, rng, need):
    """輪：G1 → G2 → G3 → T。一周が need 世代以上の、48 の倍数"""
    for _ in range(40):
        ii = [rng.integers(len(L), size=400000) for L in ring]; tot = sum(L[i] for L, i in zip(ring, ii))
        dx, dy, dz = (T[2][c] - G1[2][c] - tot[:, c + 1] for c in range(3)); dt = T[1] - G1[1] - tot[:, 0]; best = None
        for e in np.nonzero((dz == 0) & (dx % 15 == 0) & (dy % 15 == 0) & (dt % 4 == 0))[0]:
            ax, ay = int(dx[e]) // 15, int(dy[e]) // 15
            # G1 の上 ka、G2 の上 kb、G3 の上 kc、T の上 m（数 0 の位置より手前）：x: -kb - m = ax, y: ka - kc = ay
            for ka in range(ks["k2"] + 5, 90):
                for m in range(-12, -6):
                    kb, kc = -ax + m * -1, ka - ay; loop = P * (ka + kb + kc - m) - int(dt[e])
                    if kc < 5 or kb < 5 or loop < need or loop % GP or (best and loop >= best[0]):
                        continue
                    best = (loop, e, ka, kb, kc, m)
        if best:
            loop, e, ka, kb, kc, m = best; l2 = add(G1, ka, ring[0][ii[0][e]], NX); l3 = add(l2, kb, ring[1][ii[1][e]], NY); t = add(l3, kc, ring[2][ii[2][e]], X)
            assert np.array_equal(t[2], T[2] + 15 * m * V(*X)) and t[1] - P * m - T[1] == loop, (t, T, m, loop)
            return loop // GP, l2, l3, dict(ka=ka, kb=kb, kc=kc, m=m)
    return None


def build(o):
    lib = gunlib(os.path.join(o, "gunlib.pkl"))
    for obj, T, ln, ks, (_, a, b), ring, rng in design(o):
        lat = ln["S"][1] - T[1] + P * 30; need = lat + GP * b + 600; r = close(T, ln["G1"], ks, ring, rng, need)
        if r:
            N, ln["G2"], ln["G3"], k2 = r; ks.update(k2); return dict(obj=obj, lines=ln, ks=ks, slots=(0, a, b), N=N, lib=lib)
        print("輪が閉じない", need)
    return None


def start(D, n):
    """t = 0 の形。どの列も、前から動き続けていた状態にする（T の合図は、これから数 0 の位置を通る）"""
    ln, ks, N = D["lines"], D["ks"], D["N"]; on = lambda s: s % N in D["slots"]
    # 各列：(最初に当たる場所, 最後に使う場所, 1 になる枠)。場所は列の上の k、最初の場所までは銃の列のまま
    use = {"T": (ks["m"], max(ks["kT"], ks["k1"]), 1), "G1": (0, max(ks["ka"], ks["k2"]), 0), "b2": (0, ks["k3"], 1), "b3": (0, ks["k4"], 0), "b4": (0, ks["k5"], 1), "b5": (0, ks["k6"], 0),
           "S": (0, 40, 1), "A": (0, max(ks["kA_X1"], ks["kA_X3"]), 0), "X1": (0, 60, 1), "X3": (0, 60, 1), "G2": (0, ks["kb"], 0 + 1), "G3": (0, ks["kc"], 0)}
    parts = {}; T0 = ln["T"][1] - P * 4                                      # この時刻に、枠 0 の合図が数 0 の手前 60 マスにいる
    for nm, (k0, k1, pos) in use.items():
        d, tau, q = ln[nm]; tau = tau - T0; cells = []
        kg = k0 - 4                                                        # 銃の出口（列の上の場所）。ここを過ぎた枠は宇宙船として置く
        s0 = int(np.ceil((120 - tau - P * (kg + 0)) / GP))                    # 時刻 120 に kg にまだ届いていない最初の枠
        t1 = tau + GP * s0; u, ph = divmod(120 - t1, P); core, cp = D["lib"][ph]; m = next(m for m in OR if tuple(m @ V(*Z)) == d)
        cells.append(core @ m.T + u * 15 * V(*d) + q - (m @ cp + orient_off(m, Z)))
        for s in range(s0 - 1, s0 - 400, -1):
            k = (0 - tau - GP * s) / P                                       # t = 0 での場所
            if k > k1 + 8:
                break
            bit = 1 if k < k0 else int(on(s) == bool(pos))
            if nm == "T" and k >= k0 and s < 0:
                bit = 0                                                    # 前の周の合図はない（これが最初）
            if nm != "T" and s < 0 and k >= k0:
                bit = 0 if nm == "G3" and s + N in D["slots"] and s + N > 0 else 1 - pos     # G3 のすき間が、まだ手前にいる合図 a, b を通す
            if bit:
                cells.append(SH[d].at(0 - tau - GP * s) + q)
        parts[nm] = np.concatenate(cells)
    parts["block"] = D["obj"] + [0, 0, 15 * n]
    c = np.concatenate(list(parts.values())); u = np.unique(c, axis=0); assert len(u) == len(c), "部品が重なった"
    return u, T0


def crop(c, lo, hi):
    """箱の外へ丸ごと出た宇宙船を消す"""
    o = np.maximum(c - hi, lo - c).max(1)                                   # 正なら箱の外
    if o.max() <= 0:
        return c
    w = np.nonzero(o > -40)[0]; pr = cKDTree(c[w]).query_pairs(9, p=np.inf, output_type="ndarray")
    _, lab = connected_components(coo_matrix((np.ones(len(pr), np.int32), (pr[:, 0], pr[:, 1])), (len(w), len(w))), directed=False)
    mn = np.full(lab.max() + 1, 1 << 40); np.minimum.at(mn, lab, o[w]); keep = np.ones(len(c), bool); keep[w[mn[lab] > 0]] = False
    return c[keep]


def count(c, obj):
    """数を覚える静物の位置（まわりに何もなく、15 の倍数の所にあれば、その数）"""
    s = c[(np.abs(c[:, 0]) < 14) & (np.abs(c[:, 1]) < 14) & (c[:, 2] > -8)]; b = s[(s[:, 0] >= 0) & (s[:, 0] < 2) & (s[:, 1] >= 0) & (s[:, 1] < 2) & (s[:, 2] % 15 == 0)]
    return int(b[0, 2]) // 15 if len(s) == len(b) == len(obj) and len(set(b[:, 2].tolist())) == 1 else None


def main():
    o = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 2; f = os.path.join(o, "machine.pkl"); t0 = time.time()
    if not os.path.exists(f):
        D = build(o)
        if D is None:
            print("設計が見つからない"); return
        pickle.dump(D, open(f, "wb"))
    D = pickle.load(open(f, "rb")); N = D["N"]; print(f"設計（{time.time() - t0:.0f} 秒）一周 {N} 枠 = {N * GP} 世代、合図の枠", D["slots"], D["ks"], flush=True)
    c, T0 = start(D, n); print("最初", len(c), "セル、大きさ", (np.ptp(c, axis=0) + 1).tolist(), flush=True); np.save(os.path.join(o, f"machine_n{n}.npy"), c)
    lo, hi = c.min(0) - 30, c.max(0) + 30; hi[2] = max(hi[2], 15 * n + 60); k = np.sort(key(c)); last = None
    for t in range(GP, N * GP * (n + 2) + 1, GP):
        k = fast(k, GP); c = unkey(k)
        if t % (GP * 2) == 0:
            c = crop(c, lo, hi); k = np.sort(key(c))
        v = count(c, D["obj"])
        if v is not None and v != last:
            print(f"  {t} 世代（{t / N / GP:.2f} 周）: 数 {v}", flush=True); last = v
        if t % (N * GP) == 0:
            lap = t // (N * GP); rest = {tuple(x) for x in c.tolist()} - ({tuple(x) for x in (D["obj"] + [0, 0, 15 * v]).tolist()} if v is not None else set())
            print("   前の周と、静物のほかは同じ" if lap > 1 and rest == prev else "   前の周と違う" if lap > 1 else "", flush=True); prev = rest
            print(f"  {t // (N * GP)} 周: {len(c)} セル、数 {v}、{time.time() - t0:.0f} 秒", flush=True)
            np.save(os.path.join(o, f"machine_n{n}_lap{t // (N * GP)}.npy"), c)
    np.save(os.path.join(o, f"machine_n{n}_end.npy"), c)


if __name__ == "__main__":
    main()
