"""3,6/5：logic36_compile.py の置き方が、論理（logic36_logic.py）のとおりに必ず動くことの検査。
考え方：2 つの部品のセルがいつも（どれかの軸で）3 マス以上離れていれば、両方に隣りあうマスはなく、互いに影響しない。部品は次の 4 つ。
  列の通り道（銃の後ろ向きの宇宙船も含めて、両方向に無限に長い角柱とみなす）、銃の箱、衝突の箱、カウンターの乱れの箱
 1. 衝突：どれも logic36_kinds.py で合格した種類か
 2. 列どうし：決めた衝突をする組のほかは、通り道が 3 マス以上離れているか
 3. 銃：はじめの衝突より手前に、箱がどの部品とも離れた置き場所があるか
 1b. 消す枠のずれ m が、2 本の列の時刻と合っているか。箱が、通り道の交わる所にあるか
 1c. カウンターの列と、±1 の型（空ける枠）が、検査した部品とまったく同じか
 1d. 置き方に書かれた衝突の場所（ka, kb）が、列の位置から決まる場所と合っているか。どの列でも、消される場所がすべて、ほかの列を消す場所より手前か
 0. 1 コマの枠数 N が 400 以上か（補題 4 の仮定）。命令表に出るカウンターと、部品の置き場所の一覧（base）と、カウンターの一覧（regs）が合うか。カウンターの列の名前を持つ列は、どれも検査した部品の列か
 0b. 配線の書き方（logic36_logic.py の wiring）：決まった項目だけか、値が整数か、中継の元をたどれるか、カウンターの中の列が衝突の表に出ないか
 4. 衝突の箱が、当事者でない列や、ほかの箱と離れているか。同じ列の上の衝突どうしも離れているか
usage: python -X utf8 logic36_layout_proof.py DIR 置き方.pkl"""
import json
import os
import sys

import numpy as np

import logic36_kinds as K
import logic36_r110 as R
import logic36_r110_proof as PF
from logic36_circuit import GP, OR, V
from logic36_compile import module
from logic36_logic import read_layout, wiring

INF = 10**17; I64 = lambda v: np.asarray(v, dtype=np.int64)               # INF は、wiring が判定できると認める大きさ（10^15）より十分に大きい
WA, WB = PF.WA, PF.WB


BOXES = "runs/logic_3-6-5_kind_boxes.json"                                # 衝突の種類ごとの、広げた箱（logic36_kill_time.py の grown）


def prism(l):
    i = R.ax(l[0]); lo, hi = I64(l[2]) + I64(WA), I64(l[2]) + I64(WB); lo[i], hi[i] = -INF, INF; return lo, hi


def near(lo, hi, LO, HI):
    """箱 (lo, hi) と 3 マス以上離れていない箱の番号"""
    return np.flatnonzero(np.maximum(LO - hi, lo - HI).max(1) < 3) if len(LO) else np.zeros(0, int)


def splash(o):
    """カウンターの乱れの箱（部品の座標）。module_proof が記録した場所を、3 マス以内でつながる塊に分けて箱にする。静物は上へ限りなく動くので、上は無限とみなす"""
    from scipy import ndimage
    c = np.unique(np.concatenate([np.load(os.path.join(o, f"module_splash_{x}.npy")) for x in ("+0", "-1", "T0", "T1")]), axis=0).astype(np.int64); B = []
    m = c.min(0); g = np.zeros(np.ptp(c, axis=0) + 1, bool); g[tuple((c - m).T)] = True; lab, n = ndimage.label(ndimage.binary_dilation(g, np.ones((3, 3, 3)), iterations=1), np.ones((3, 3, 3)))
    ii = lab[tuple((c - m).T)]
    for i in range(1, n + 1):
        x = c[ii == i]; lo, hi = x.min(0), x.max(0); hi = hi.copy()
        if hi[2] > -30:
            hi[2] = INF
        B.append((lo, hi))
    return B


def settle(D):
    """衝突の場所 ka・kb を、列の位置と衝突の種類から計算した値に置きかえた配置。check は、書いてある値が 3 目盛りまでずれていても通すので、はじめの形を作るときなど、場所を使うプログラムは、先にこれを通す"""
    kinds = json.load(open(K.OUT))["kinds"]; T = K.table(kinds); out = []
    for a, ka, b, kb, m in D["kill"]:
        A, B = D["L"][a], D["L"][b]; da, db = tuple(int(v) for v in A[0]), tuple(int(v) for v in B[0]); r = T[(da, db)][K.norm(da, A[1], A[2], db, B[1], B[2])]
        (_, t0, q0), (_, t1, q1) = K.lines_of(kinds[r[0]], r[1]); u, v = K.raw(da, A[1], A[2], db, B[1], B[2]), K.raw(da, t0, q0, db, t1, q1); out.append((a, u[5] - v[5], b, v[4] - u[4], m))
    return {**D, "kill": out}


def check(o, D, guns=None, log=print):
    kinds = json.load(open(K.OUT)); GB = json.load(open(BOXES)); T = K.table(kinds["kinds"]); L, kill = D["L"], D["kill"]; nm = list(L); PART = {"T", "A0", "A1", "W0", "W1", "W2"}; bad = wiring(D)
    if bad:
        return bad, {}, {}
    reg = lambda n: n.split(".")[1] if "." in n and (n.split(".")[0] in PART or n[0] in "LK") else None      # カウンターの部品の列なら、その番号
    inner = lambda n: n[0] in "LK" and "." in n                              # カウンターの中の銃の列（銃は部品の計算に入っている）
    if D["N"] < 400:                                                        # 0. 補題 4・6 が使う条件
        bad.append(("コマの枠数", D["N"]))
    if not {i[1] for i in D["prog"]} <= set(D["regs"]) or set(D["regs"]) != set(D["base"]):
        bad.append(("カウンターの一覧", sorted(D["regs"]), sorted(D["base"])))
    _, inp, own, pat = module(o); part = {**inp, **own}; bad += [("カウンターにない列", n) for n in nm if reg(n) is not None and n not in {f"{p}.{r}" for p in part for r in D["base"]}]
    LO, HI = (np.array(v) for v in zip(*(prism(L[n]) for n in nm))); ix = {n: i for i, n in enumerate(nm)}; pair = {(a, b) for a, _, b, _, _ in kill} | {(b, a) for a, _, b, _, _ in kill}
    for i, n in enumerate(nm):                                              # 2. 列どうし
        for j in near(LO[i], HI[i], LO, HI):
            if j > i and (n, nm[j]) not in pair and not (reg(n) is not None and reg(n) == reg(nm[j])):
                bad.append(("列と列", n, nm[j]))
    E = []
    for a, ka, b, kb, m in kill:                                            # 1. 衝突の種類と箱
        A, B = L[a], L[b]; da, db = tuple(int(v) for v in A[0]), tuple(int(v) for v in B[0]); r = T.get((da, db), {}).get(K.norm(da, A[1], A[2], db, B[1], B[2])); res = kinds["result"].get(str(r[0])) if r else None
        if res is None or not res[0]:
            bad.append(("衝突の種類", a, b, r, res and res[0])); continue
        m_ = OR[r[1]]; (_, t0, q0), (_, t1, q1) = K.lines_of(kinds["kinds"][r[0]], r[1]); u, v = K.raw(da, A[1], A[2], db, B[1], B[2]), K.raw(da, t0, q0, db, t1, q1)
        if u[0] + GP * m != v[0]:                                           # a の枠 s が消すのは、b の枠 s + m か
            bad.append(("枠のずれ", a, b, m, u[0], v[0]))
        off = I64(A[2]) + 15 * (u[5] - v[5]) * V(*da) - q0           # 基準点は、2 本の列の位置から決める（ka は配線のときの表し方で、同じ衝突の別の表し方だと 1 ずれる）
        if res[2] is None:
            continue
        x = I64(GB[str(r[0])]) @ m_.T; lo, hi = x.min(0), x.max(0); s = R.ax(da)
        lo, hi = lo + off, hi + off; i1, i2 = R.ax(da), R.ax(db); cl, ch = np.full(3, -INF), np.full(3, INF); cl[i1], ch[i1], cl[i2], ch[i2] = B[2][i1] - 2, B[2][i1] + 7, A[2][i2] - 2, A[2][i2] + 7
        if np.maximum(lo - ch, cl - hi).max() > 3:                          # 箱（予定どおりの無傷の宇宙船と違うマス、消される宇宙船が最後に無傷でいるときのマス、2 本の列の交わる所を、全部入れた箱）は、2 本の通り道が交わる所の 3 マス以内にないとおかしい
            bad.append(("箱の場所", a, b))
        E.append((a, b, lo, hi))
    if True:                                                                # カウンターの列が、検査した部品（今の module）と同じか。上の乱れが、信号線と判定の列から離れているか
        bad += [("型", k, w) for k in D["pat"] for w in set(pat[k]) | set(D["pat"][k]) if sorted(pat[k].get(w, [])) != sorted(D["pat"][k].get(w, []))]
        for r, (Q, t) in D["base"].items():
            bad += [("部品の列", n, r) for n, (d, a, q) in part.items() if f"{n}.{r}" not in L or tuple(L[f"{n}.{r}"][0]) != tuple(d) or L[f"{n}.{r}"][1] != a + t or (np.asarray(L[f"{n}.{r}"][2]) != I64(q) + I64(Q)).any()]
        for lo, hi in splash(o):
            if hi[2] == INF:
                bad += [("上の乱れと信号線", n) for n in ("W0", "W1", "W2") if len(near(lo, hi, *(v[None] for v in prism(part[n]))))]
    for r, (Q, t) in D["base"].items():                                     # カウンターの乱れの箱
        for lo, hi in splash(o):
            E.append((f".{r}", f".{r}", lo + I64(Q), hi + I64(Q)))
    own = lambda n, e: n in e[:2] or (e[0][0] == "." and reg(n) == e[0][1:])
    for e in E:                                                             # 4. 衝突の箱と列
        bad += [("箱と列", e[:2], nm[j]) for j in near(e[2], e[3], LO, HI) if not own(nm[j], e)]
    for i, e in enumerate(E):
        for f in E[i + 1:]:
            if np.maximum(f[2] - e[3], e[2] - f[3]).max() < 3 and not (e[0][0] == "." and e[0] == f[0]):      # 同じカウンターの中の箱どうしは、部品の計算で一緒に確かめてある
                bad.append(("箱と箱", e[:2], f[:2]))
    at = lambda l, x: (int(x[R.ax(l[0])]) - int(l[2][R.ax(l[0])])) * int(np.sum(l[0])) / 15; ph, pk = {}, {}      # 1d. 列 l の上の、点 x の場所（15 マス単位）
    for a, ka, b, kb, m in kill:
        xa, xb = at(L[a], L[b][2]), at(L[b], L[a][2]); pk.setdefault(a, []).append(xa); ph.setdefault(b, []).append(xb)
        if max(abs(xa - ka), abs(xb - kb)) > 3:
            bad.append(("衝突の場所", a, b, ka, round(xa, 1), kb, round(xb, 1)))
    bad += [("順番", n, max(ph[n]), min(pk[n])) for n in pk if n in ph and max(ph[n]) >= min(pk[n])]
    G = {}
    for n in nm:                                                            # 3. 銃：芯の箱は、置いた点から進む向きに -51〜22、横に -2〜7（logic36_gun_boxes.py）。向きによる裏返しも含むよう、-72〜34、±12 で調べる
        if inner(n):
            continue
        d, t, q = L[n]; i = R.ax(d); k0 = min([k for a, ka, b, kb, m in kill for k in ([ka] if a == n else []) + ([kb] if b == n else [])] or [-20]); lim = k0 - 4
        for g in range(lim, lim - 400, -1):
            c = I64(q) + 15 * g * V(*d); e = c - 60 * V(*d); c = c + 22 * V(*d); lo, hi = np.minimum(c, e) - 12, np.maximum(c, e) + 12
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
