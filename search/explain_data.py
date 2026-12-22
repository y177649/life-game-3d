"""解説動画に使う、本物の計算の記録を作る（どれも規則どおりに 1 世代ずつ計算したもの）。
usage: python -X utf8 explain_data.py 1+1の記録.npz DIR      → DIR/data.pkl（logic36_whole_record.py の記録が要る）"""
import json
import pickle
import sys

import numpy as np

import logic36_module2 as M2
import logic36_r110 as R
from logic36 import P
from logic36_circuit import SH, V
from logic36_compile import module
from logic36_independent import read, run
from logic36_layout_proof import check
from logic36_logic import read_layout
from logic36_video import scene_not
from logic36_whole import cull_table
from logic36_whole_video import Scene
from make_video import step

PARTS = "runs/logic36_parts"


def turn(c):
    """銃：撃つ向きを y 軸にそろえる"""
    a = int(np.argmax(np.ptp(run(c, 480), axis=0))); return np.roll(c, 1 - a, axis=1)


def main(rec, o):
    D = {}; R.init(PARTS); g0 = turn(read("runs/gun_3-6-5_p48_min58.rle3")); m = g0.mean(0); c = run(g0, 480); out = []
    for i in range(240):
        w = c[(np.abs(c - m)[:, 1] < 190) & ((c - m)[:, 1] > -8)]; out.append(w - m); c = run(c, 1); c = c[np.abs(c - m)[:, 1] < 260]
    D["gun"] = out; c = run(g0, 1440); D["gun_far"] = []
    for i in range(96):
        D["gun_far"].append(c[np.abs(c - m)[:, 1] < 900] - m); c = run(c, 1)
    s = read("runs/ship_3-6-5_p20_3c4.rle3"); a = int(np.argmax(np.abs(run(s, 20).min(0) - s.min(0)))); s = np.roll(s, 1 - a, axis=1); s = s if (run(s, 20).min(0) - s.min(0))[1] > 0 else s * [1, -1, 1]; D["ship"] = [run(s, i) - s.min(0) for i in range(41)]
    D["not"] = [(x[0], x[1], x[2]) for x in scene_not()]; print("not", len(D["not"]), flush=True)
    L, inp, own, pat = module(PARTS); blk = np.array(L.D["block"], np.int64); td, tt, tq = inp["T"]
    for n in (0, 1):
        e = blk + [0, 0, 15 * n]; fr = []
        for t in range(48 * 2 + 360):
            if t in (0, 48):
                e = np.concatenate([e, SH[td].at(tt % P - 160) + tq])
            if t % 3 == 0:
                fr.append(e[np.abs(e[:, 0]) < 95])
            e = M2.run(e, 1, 200000)
        left = e[np.abs(e[:, 0]) < 60]; assert M2.same(left, blk + [0, 0, 15 * n]); D[f"test{n}"] = fr; print("判定", n, "通り抜けた宇宙船のセル", len(e) - 4, flush=True)
    r = np.random.default_rng(5); x = np.argwhere(r.random((20, 20, 20)) < .12); D["explode"] = []
    for i in range(14):                                                     # 平らな世界の規則（2・3 で生き残り、3 で生まれる）を、26 マスの隣で
        D["explode"].append(x); x = step(x, (2, 3), (3,)); x = x[((x >= 0) & (x < 20)).all(1)]
    D["random"] = []
    for k in range(6):
        x = np.argwhere(np.random.default_rng([11, 3, 24, 8, 40, 61][k]).random((9, 9, 9)) < [.10, .16, .2, .13, .24, .18][k]); h = []
        for i in range(60):
            h.append(x); x = run(x, 1) if len(x) else x
        D["random"].append(h)
    sh = {x["id"]: x for x in json.load(open("ships/ships.json", encoding="utf8"))}; D["new"] = []
    from make_video import SHIPS4, parse
    for sid, _ in SHIPS4:
        x = np.asarray(sh[sid]["cells"]); h = []
        for i in range(56):
            h.append(x); x = step(x, *parse(sh[sid]["rule"]))
        D["new"].append((sh[sid]["rule"], h))
    z = np.load(rec); F, C, N, base = z["frames"], z["close"], z["counts"], z["base"]
    for r_, nm, back in ((0, "minus", 800), (1, "plus", 3900)):
        x = int(N[r_ + 1][0]); q = C[(C[:, 1] == r_) & (C[:, 0] <= x + 60) & (C[:, 0] > x - back)]; h = []; k, was = 0, False
        for t in np.unique(q[:, 0]).tolist():
            c = q[q[:, 0] == t][:, 2:]; on = bool(((c[:, 2] < -25) & (np.abs(c[:, :2] - 1) < 14).all(1)).any()); k += on and not was; was = on; h.append((t, k, c))
        D[nm] = h; print(nm, len(h), "隻", k, flush=True)
    path = "runs/logic_3-6-5_addmachine_layout.json.gz"; Y = read_layout(path); S = Scene(Y, base); g_ = check(PARTS, Y)[2]; ev = {n: [] for n in Y["L"]}
    for a, ka, c, kb, m_ in Y["kill"]:
        ev[a].append(ka); ev[c].append(kb)
    S.cut = cull_table(PARTS, Y, g_, ev)[0]; G = np.unique(F[:, 0]); p = F[F[:, 0] == G[0]][:, 1:]; S.fit(p[S.cls(p) != 3].astype(float)); W = []
    for g, q in zip(G, np.split(F[:, 1:], np.flatnonzero(np.diff(F[:, 0])) + 1)):
        q = S.tidy(q); W.append((int(g), S.pr(q).astype(np.float32) / 2, S.cls(q).astype(np.uint8)))
    D["whole"] = W; D["base"] = S.pr(base) / 2; D["counts"] = N.tolist(); pickle.dump(D, open(f"{o}/data.pkl", "wb"), 4); print("全体", len(W), "コマ")


if __name__ == "__main__":
    main(*sys.argv[1:3])
