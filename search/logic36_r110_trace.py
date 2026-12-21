"""3,6/5：logic36_r110_run.py と同じ計算を、S だけでなく 18 本の列すべて・すべての枠について 48 世代ごとに論理の計算と比べる。
食い違いが出たら、最初の場所と時刻、近くの列・銃・J を表示して止まる。
usage: python -X utf8 logic36_r110_trace.py plan.json M 段数 seed 番号"""
import json
import sys
import time

import numpy as np
from scipy.spatial import cKDTree

import logic36_r110 as R
import logic36_r110_run as U
from logic36 import key
from logic36_circuit import GP, P, SH, V, Z

def whole(c, keep):
    """残すセルから 9 マス以内でつながるセルも残す：宇宙船は位相によって 9 マス離れた部分に分かれるため"""
    keep = keep.copy(); r = np.flatnonzero(~keep); new = np.flatnonzero(keep)
    while len(r) and len(new):
        d, _ = cKDTree(c[new]).query(c[r], k=1, p=np.inf, distance_upper_bound=9.5); h = d < 9.5; new = r[h]; keep[new] = True; r = r[~h]
    return keep


if __name__ == "__main__":
    pl = json.load(open(sys.argv[1]))[int(sys.argv[5])]; M, G, seed = map(int, sys.argv[2:5]); R.init("results/logic36_parts")
    Q, guns, sl, jl = U.setup(pl, M, G, seed); K = Q.K; T = Q.T
    parts = [c + i * T for c in guns.values() for i in range(M)] + [SH[jl[0]].at(-jl[1] - GP * s) + jl[2] + i * T for i, s in Q.J]
    c0 = np.concatenate(parts); assert len(np.unique(c0, axis=0)) == len(c0), "部品が重なった"
    pts = [c + i * T for c in guns.values() for i in (0, M - 1)] + [np.array([l[2] + 15 * x[0] * V(*l[0]) + i * T for x in Q.by[n] for i in range(M)]) for n, l in Q.L.items()]; pts = np.concatenate(pts); lo, hi = pts.min(0) - 120, pts.max(0) + 120
    last = sl[-1] + G * K; Tend = Q.L["S"][1] + GP * last; C = U.Sim(c0); t0 = time.time(); n = 0; jk = (Q.L["S"][2] - jl[2]) @ V(*jl[0]) / 15
    print("K", K, "T", T.tolist(), "M", M, "世代", Tend, "J の向き", jl[0], flush=True); ng = []
    while C.t < Tend and not ng:
        C.run(GP); t = C.t; c = C.cells(); ks = np.sort(key(c)); E, W, I = [], [], []
        for nm, l in Q.L.items():
            evs = [x[0] for x in Q.by[nm]] + [x[3] for v in Q.by.values() for x in v if x[1] == nm]; d = V(*l[0]); g0 = int(np.floor(Q.k0[nm])) - (8 if nm == "S" else 0)
            for s in range(Q.s0[nm], (t - l[1] - P * (g0 - 1)) // GP + 1):
                k = (t - l[1] - GP * s) / P
                if k < g0 - 1 or any(abs(k - e) < 2.6 for e in evs):
                    continue
                cells = SH[l[0]].at(t - l[1] - GP * s) + l[2]
                for i in range(M):
                    x = cells + i * T
                    if nm == "S" and (i, s) in Q.J and abs(k - (Q.k0["S"] - 5)) < 4:
                        continue
                    if (x.min(0) < lo).any() or (x.max(0) > hi).any():
                        continue
                    b = Q.bit(nm, i, s, k) if not (nm == "S" and (i, s) in Q.J and k < Q.k0["S"] - 5) else 1
                    E.append(x); W.append(b); I.append((nm, i, s, round(k, 1), x[0].tolist()))
        if E:
            q = key(np.concatenate(E)); p = np.minimum(np.searchsorted(ks, q), len(ks) - 1); ln = np.array([len(e) for e in E]); h = np.add.reduceat((ks[p] == q).astype(np.int64), np.r_[0, np.cumsum(ln)[:-1]]); W = np.array(W); bad = np.flatnonzero(np.where(W == 1, h != ln, h != 0)); n += len(E)
            ng = [(I[b], "あるはず" if W[b] else "ないはず", int(h[b])) for b in bad]
        if t % (GP * 8) == 0 or ng:
            keep = np.all((c >= lo) & (c <= hi), 1) | U._upstream(c, jl, Q, M, t); c = c[whole(c, keep)]; C.m = len(c); C.cur[:C.m] = key(c)
        if t % (GP * 20) == 0 or ng:
            print(f"世代 {t}/{Tend} セル {C.m} 比べた {n} 違い {len(ng)} {time.time() - t0:.0f} 秒", flush=True)
    for (nm, i, s, k, at), w, h in ng[:6]:
        near = []
        for b, l in Q.L.items():
            for j in range(M):
                r = np.array(at) - l[2] - j * T; o = [v for v in range(3) if not l[0][v]]
                if np.abs(r[o]).max() <= 45 and (b, j) != (nm, i):
                    near.append((b, j, r[o].tolist()))
                g = guns[b] + j * T; e = np.maximum(g.min(0) - at, np.array(at) - g.max(0)).max()
                if e < 40:
                    near.append(("銃 " + b, j, int(e)))
        for j in range(M):
            r = np.array(at) - jl[2] - j * T; o = [v for v in range(3) if not jl[0][v]]
            if np.abs(r[o]).max() <= 45:
                near.append(("J", j, r[o].tolist()))
        print((nm, i, "枠", s, "k", k, at), w, h, "できごと", [(round(x[0], 1), x[1], x[2]) for x in sorted(Q.by[nm])], "近く", near)
    print("結果", "違いあり" if ng else "★ すべての列・枠が一致", "比べた", n, "世代", C.t, f"{time.time() - t0:.0f} 秒")
