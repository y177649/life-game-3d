"""3,6/5：logic36_compile.py の置き方が、論理（logic36_logic.py）のとおりに必ず動くことの検査。
考え方：2 つの部品のセルがいつも（どれかの軸で）3 マス以上離れていれば、両方に隣りあうマスはなく、互いに影響しない。部品は次の 4 つ。
  列の通り道（銃の後ろ向きの宇宙船も含めて、両方向に無限に長い角柱とみなす）、銃の箱、衝突の箱、カウンターの乱れの箱
 1. 衝突：どれも logic36_kinds.py で合格した種類か
 2. 列どうし：決めた衝突をする組のほかは、通り道が 3 マス以上離れているか
 3. 銃：はじめの衝突より手前に、箱がどの部品とも離れた置き場所があるか
 4. 衝突の箱が、当事者でない列や、ほかの箱と離れているか。同じ列の上の衝突どうしも離れているか
usage: python -X utf8 logic36_layout_proof.py DIR 置き方.pkl"""
import json
import os
import sys

import numpy as np

import logic36_kinds as K
import logic36_r110 as R
import logic36_r110_proof as PF
from logic36_circuit import GP, OR, P, V, orient_off
from logic36_logic import read_layout

INF = 10**8; WA, WB = PF.WA, PF.WB


def prism(l):
    i = R.ax(l[0]); lo, hi = np.asarray(l[2]) + WA, np.asarray(l[2]) + WB; lo[i], hi[i] = -INF, INF; return lo, hi


def near(lo, hi, LO, HI):
    """箱 (lo, hi) と 3 マス以上離れていない箱の番号"""
    return np.flatnonzero(np.maximum(LO - hi, lo - HI).max(1) < 3) if len(LO) else np.zeros(0, int)


def splash(o):
    """カウンターの乱れの箱（部品の座標）。module_proof が記録した場所を、3 マス以内でつながる塊に分けて箱にする。静物は上へ限りなく動くので、上は無限とみなす"""
    from scipy import ndimage
    c = np.unique(np.concatenate([np.load(os.path.join(o, f"module_splash_{x}.npy")) for x in ("+0", "-1", "T0", "T1", "+0b", "-1b", "T0b", "T1b")]), axis=0); B = []
    m = c.min(0); g = np.zeros(np.ptp(c, axis=0) + 1, bool); g[tuple((c - m).T)] = True; lab, n = ndimage.label(ndimage.binary_dilation(g, np.ones((3, 3, 3)), iterations=1), np.ones((3, 3, 3)))
    ii = lab[tuple((c - m).T)]
    for i in range(1, n + 1):
        x = c[ii == i]; lo, hi = x.min(0), x.max(0); hi = hi.copy()
        if hi[2] > -30:
            hi[2] = INF
        B.append((lo, hi))
    return B


def check(o, D, guns=None, log=print):
    kinds = json.load(open(K.OUT)); T = K.table(kinds["kinds"]); L, kill = D["L"], D["kill"]; nm = list(L); PART = {"T", "A0", "A1", "W0", "W1", "W2"}; bad = []
    reg = lambda n: n.split(".")[1] if "." in n and (n.split(".")[0] in PART or n[0] in "LK") else None      # カウンターの部品の列なら、その番号
    inner = lambda n: n[0] in "LK" and "." in n                              # カウンターの中の銃の列（銃は部品の計算に入っている）
    LO, HI = (np.array(v) for v in zip(*(prism(L[n]) for n in nm))); ix = {n: i for i, n in enumerate(nm)}; pair = {(a, b) for a, _, b, _, _ in kill} | {(b, a) for a, _, b, _, _ in kill}
    for i, n in enumerate(nm):                                              # 2. 列どうし
        for j in near(LO[i], HI[i], LO, HI):
            if j > i and (n, nm[j]) not in pair and not (reg(n) and reg(n) == reg(nm[j])):
                bad.append(("列と列", n, nm[j]))
    E = []
    for a, ka, b, kb, m in kill:                                            # 1. 衝突の種類と箱
        A, B = L[a], L[b]; da, db = tuple(int(v) for v in A[0]), tuple(int(v) for v in B[0]); r = T.get((da, db), {}).get(K.norm(da, A[1], A[2], db, B[1], B[2])); res = kinds["result"].get(str(r[0])) if r else None
        if res is None or not res[0]:
            bad.append(("衝突の種類", a, b, r, res and res[0])); continue
        c = np.asarray(A[2]) + 15 * ka * V(*da); m_ = OR[r[1]]; (d0, t0, q0), _ = K.base(kinds["kinds"][r[0]]); off = c - (m_ @ q0 + orient_off(m_, d0))
        if res[2] is None:
            continue
        x = np.array(res[2]) @ m_.T; lo, hi = x.min(0), x.max(0); s = R.ax(da); vb = np.asarray(B[2]) + 15 * kb * V(*db); half = max(int(np.abs(np.array(res[2])).max()), 1)
        E.append((a, b, lo + off, hi + off))
    for r, (Q, t) in D["base"].items():                                     # カウンターの乱れの箱
        for lo, hi in splash(o):
            E.append((f".{r}", f".{r}", lo + np.array(Q), hi + np.array(Q)))
    own = lambda n, e: n in e[:2] or (e[0][0] == "." and reg(n) == e[0][1:])
    for e in E:                                                             # 4. 衝突の箱と列
        bad += [("箱と列", e[:2], nm[j]) for j in near(e[2], e[3], LO, HI) if not own(nm[j], e)]
    for i, e in enumerate(E):
        for f in E[i + 1:]:
            if np.maximum(f[2] - e[3], e[2] - f[3]).max() < 3 and not e[0][0] == f[0][0] == ".":
                bad.append(("箱と箱", e[:2], f[:2]))
    G = {}
    for n in nm:                                                            # 3. 銃：芯の箱は、置いた点から進む向きに -51〜22、横に -2〜7（logic36_gun_boxes.py）。向きによる裏返しも含むよう、-72〜34、±12 で調べる
        if inner(n):
            continue
        d, t, q = L[n]; i = R.ax(d); k0 = min([k for a, ka, b, kb, m in kill for k in ([ka] if a == n else []) + ([kb] if b == n else [])]); lim = D.get("top", {}).get(n, k0) - 4
        for g in range(lim, lim - 400, -1):
            c = np.asarray(q) + 15 * g * V(*d); e = c - 60 * V(*d); c = c + 22 * V(*d); lo, hi = np.minimum(c, e) - 12, np.maximum(c, e) + 12
            if any(nm[j] != n for j in near(lo, hi, LO, HI)) or any(np.maximum(lo - x[3], x[2] - hi).max() < 3 for x in E) or any(np.maximum(lo - x[1], x[0] - hi).max() < 3 for x in G.values()):
                continue
            G[n] = (lo, hi, g); break
        else:
            bad.append(("銃が置けない", n))
    return bad, dict(列=len(nm), 衝突=len(kill), 箱=len(E), 銃=len(G)), {n: v[2] for n, v in G.items()}


if __name__ == "__main__":
    o = sys.argv[1]; D = read_layout(sys.argv[2]); bad, s, g = check(o, D); print("★ 合格" if not bad else f"不合格 {len(bad)}", s)
    import collections
    print(collections.Counter(b[0] for b in bad)); print(bad[:12])
