"""3,6/5：±1 の部品を、本物の銃 2 台（58 セル、周期 48）と、使わない枠を消す門の列 2 本で動かす。門とずらす列の宇宙船は、決まった枠に直接置く。
usage: python -X utf8 logic36_module2.py DIR [秒]"""
import collections
import json
import os
import pickle
import sys
import time
from multiprocessing import Pool

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

import logic36_r110 as R
from logic36 import P, Z
from logic36_circuit import SH, V
from logic36_module import LAT, Mod, run, same

KA, KB0 = -62, -72; HX = ((1, 0, 0), (-1, 0, 0))


def at(l, k):
    """列 l=(τ,q) を k×15 マス先から見た同じ列"""
    return (Z, int(l[0] + P * k), l[1] + 15 * k * V(*Z))


def guns(M, kb, T0):
    a, sa = R.place(at(M.lane[0], KA), T0); b, sb = R.place(at(M.lane[1], kb), T0); return a, sa, b, sb


def streams_ok(M, kb, T=900):
    """2 台の銃だけで、どちらの上向きの列も乱れないか（時刻 T に z > 15KA+120 にある宇宙船が、予定の場所とぴったり同じか）"""
    a, sa, b, sb = guns(M, kb, 0); u = np.concatenate([a, b])
    if len(np.unique(u, axis=0)) != len(u):
        return False
    z0 = 15 * KA + 120
    e, t0 = u, 0
    for t in (T, T + 480):
        e = run(e, t - t0, 2 * len(u) + 20000); t0 = t; w = []
        for l, s0 in ((0, sa), (1, sb)):
            s = s0
            while True:
                c = SH[Z].at(t - M.lane[l][0] - 48 * s) + M.lane[l][1]
                if c[:, 2].max() < z0:
                    break
                w.append(c); s += 1
        w = np.concatenate(w)
        if not same(e[e[:, 2] >= z0], w[w[:, 2] >= z0]):
            return False
    return True


def gate(M, l, rng, k):
    """線 l を z = 15k で消す列（±x 向き）"""
    d = HX[rng.integers(2)]; B = R.LK(d, Z); L = B[rng.integers(len(B))]; t, q = at(M.lane[l], k)[1:]; j = int(np.dot(q - L[1:4], d)) // 15
    return d, int(t - L[0]), q - L[1:4]


def board(M, G, kb, ops, gap, T0=0):
    """ops（+1/-1 の並び）を続けて行う盤面。戻り値：最初から置くセル（銃 2 台）、あとから入れる宇宙船 S、終わりの時刻、使った枠。
    S の 1 つ (向き, t, q, 入れる時刻) は、時刻 τ に SH[向き].at(τ - t) + q にいる。ずらす列と門の列の宇宙船"""
    a, sa, b, sb = guns(M, kb, T0); s = max(sa, sb) + 8; use, sac = {}, set()
    for o in ops:
        u, c = M.slots(M.D["plus" if o > 0 else "minus"], s, gap); use.update(u); sac |= c; s = max(x[1] for x in list(u) + list(c)) + 3
    end = s + 2; on = set(use) | sac; S = []
    for (l, s), c in use.items():
        S += [ship(o, x + 48 * s, q, M.lane[l][1]) for o, x, q in (M.X[l, v] for v in M.path[l, c])]
    for l, s0 in ((0, sa), (1, sb)):
        d, t, q = G[l]; S += [ship(d, t + 48 * s, q, M.lane[l][1]) for s in range(s0, end + 30) if (l, s) not in on]
    T1 = int(max(M.arrive(l, x, s) for (l, s), x in use.items())) + 400; return [a, b], S, T1 - T0, (use, sac, end)


FAR, OUT = 150, 220                                                         # 宇宙船は、列の軸から FAR マス手前に来たときに盤面に入れる


def ship(d, t, q, lane_q):
    """列（z 向き、横の位置 lane_q）に横から近づく宇宙船。列の軸まで FAR マスになる時刻を足して返す"""
    c = SH[d].at(0).mean(0) + q; gap_ = float(np.dot(np.asarray(lane_q, float) - c, d))    # 時刻 t に、列の軸まであと何マスか
    return d, t, q, int(np.floor(t + (gap_ - FAR) / .75))


def far_drop(e, zb, OUT=OUT):
    """列から OUT - 40 マスより遠いセル（銃の後ろ zb より下も、下がった分だけ遠いとみなす）を、2 マス以内でつながる塊に分け、平均の距離が OUT を超えた塊を丸ごと捨てる（形を途中で切らない）。
    横へ飛び去る門の宇宙船と、銃が後ろ（-z）へ撃つ宇宙船で、どちらも戻ってこない"""
    r = np.maximum(np.maximum(np.abs(e[:, 0]), np.abs(e[:, 1] - 5)), zb - e[:, 2] + OUT - 40); idx = np.nonzero(r > OUT - 40)[0]
    if not len(idx):
        return e
    pr = cKDTree(e[idx]).query_pairs(2, p=np.inf, output_type="ndarray"); m = len(idx)
    k, lab = connected_components(coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(m, m)), directed=False)
    far = np.bincount(lab, r[idx], k) / np.bincount(lab, None, k) > OUT; keep = np.ones(len(e), bool); keep[idx[far[lab]]] = False; return e[keep]


def play(K, S, T, T0=0, full=False, cap=80000, zb=None, out=OUT):
    """K を T0 から T 世代進める。S の宇宙船は、入れる時刻に、その時刻の形で入れる（full なら全部を最初から置く）。
    入れる前の宇宙船は、通り道（列から FAR マス以上離れた横向きの線）にほかのものがないので、最初から置いた場合と同じ動きをする。
    zb：これより 40 マス以上下のものは捨てる（既定は K のいちばん下 - 60）。out：列からこの距離より遠い塊を捨てる（横に銃を置くなら、銃より 100 マス以上外にする）。戻り値：時刻 T0+T のセル（セルが cap 個を超えたら None）"""
    S = sorted(S, key=lambda x: -1e18 if full else x[3]); e = np.concatenate(K); t, i, end = T0, 0, T0 + T; zb = int(e[:, 2].min()) - 60 if zb is None else zb
    while True:
        add = []
        while i < len(S) and (full or S[i][3] <= t):
            d, r, q, _ = S[i]; i += 1; add.append(SH[d].at(t - r) + q)
        if add:
            e = np.unique(np.concatenate([e] + add), axis=0)
        if t >= end:
            return e
        n = min(end, S[i][3] if i < len(S) else end, t + 200) - t; e = run(e, n, cap); t += n
        if len(e) >= cap:
            return None
        if not full:                                                        # 遠ざかって戻ってこないものを捨てる
            e = far_drop(e, zb, out)


def final_ok(M, e, B, n):
    """静物のまわり（z > -200、横 60 マス以内）に、動いた静物だけがあるか"""
    z = int(B[:, 2].min()); w = e[(np.abs(e[:, :2] - [0, 5]).max(1) < 60) & (e[:, 2] > -120)]; return same(w, B + [0, 0, 15 * n])


def job(a):
    R.init(sys.argv[1]); D, seed, sec = a; rng = np.random.default_rng(seed); t0 = time.process_time(); lib = json.load(open(os.path.join(sys.argv[1], "shiftlib.json"))); B = np.array(D["block"], np.int64); n = collections.Counter(); good = []
    for dt in rng.permutation(48):                                          # 2 台が共存できる時刻のずれと間隔
        for kb in KB0 - rng.permutation(12):
            M = Mod(D, dt, np.random.default_rng(0), lib); n["銃の組"] += 1
            if streams_ok(M, int(kb)):
                good.append((int(dt), int(kb))); n["銃が共存"] += 1
            if time.process_time() - t0 > sec * .35:
                break
        if time.process_time() - t0 > sec * .35 or len(good) >= 6:
            break
    while good and time.process_time() - t0 < sec:
        dt, kb = good[rng.integers(len(good))]; M = Mod(D, dt, rng, lib, int(rng.integers(2, 5))); gap = int(rng.choice([120, 144])); k0 = min(M.kz.values()); n["置き方"] += 1; bad = None
        G = [gate(M, 0, rng, k0 - 4 - int(rng.integers(3))), gate(M, 1, rng, k0 - 8 - int(rng.integers(3)))]
        for full in (False, True):                                          # 速い版で全部が合ったら、最後に全部の宇宙船を最初から置いて確かめ直す
            for ops in ((-1,), (1,), (1, -1, -1, 1, 1)):
                K, S, T, _ = board(M, G, kb, ops, gap); u = np.concatenate(K + [SH[d].at(-r) + q for d, r, q, _ in S])
                if len(np.unique(u, axis=0)) != len(u):
                    bad = "重なり"; break
                e = play(K + [B], S, T, full=full, cap=3 * len(u) + 60000 if full else 80000)                     # 全部置くと、銃が後ろへ撃つ宇宙船と飛び去る門の宇宙船が残るので、1 世代に 5 セルほど増える
                if e is None or not final_ok(M, e, B, sum(ops)):
                    bad = f"違う {len(ops)} {ops[0]}" + (" 全部置くと" if full else ""); break
            if bad:
                break
        n[bad or "できた"] += 1
        if not bad:
            return dict(M=M, G=G, kb=kb, gap=gap, seed=seed, cells=len(u)), n
    return None, n


if __name__ == "__main__":
    o = sys.argv[1]; sec = float(sys.argv[2]) if len(sys.argv) > 2 else 400; D = json.load(open(os.path.join(o, "module_words.json"))); N = int(os.environ.get("NP", 8)); n = collections.Counter(); S = []
    with Pool(N) as p:
        for g, c in p.imap_unordered(job, [(D[i % len(D)], 50 + i, sec) for i in range(N)]):
            n += c
            if g:
                S.append(g); print("できた：銃の級", g["M"].D["guns"], "時刻のずれ", g["M"].lane[1][0], "銃の間隔", (KA - g["kb"]) * 15, "最初のセル数", g["cells"], flush=True)
    print(dict(n)); pickle.dump(S, open(os.path.join(o, "module2.pkl"), "wb"))
