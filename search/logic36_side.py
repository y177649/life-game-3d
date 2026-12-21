"""3,6/5：銃の線から横に (dx,dy) ずれた線を、宇宙船が銃の横（反対向きに出る列も含む）を通って上へ抜けられるか。時刻 48 × 級 15 の総当たり。
usage: python -X utf8 logic36_side.py DIR dx,dy [dx,dy ...]"""
import collections
import json
import os
import sys
from multiprocessing import Pool

import logic36_react as A
import numpy as np

import logic36_r110_run as U
from logic36 import Z, canon, key, load, orients
from logic36_circuit import SH, V

G = {}; GUNS = ["gun_3-6-5_p288_core.rle3", "gun_3-6-5_p48_min58.rle3", "gun_36_5_p96_c34_1.rle3"]; GUNS = GUNS if not os.environ.get("G58") else GUNS[1:2]; GUNS = os.environ["GUNS"].split(",") if os.environ.get("GUNS") else GUNS; PER = int(os.environ.get("PER", 48)); K = 20; D = 110; T = 400


def go(S, n):
    """n 世代。セルが急に増えたら打ち切る（表があふれると終わらない）"""
    while n > 0:
        k = min(5, n); S.run(k); n -= k
        if S.m > 8000:
            return False
    return True


def prep(n):
    """銃を ±z に向け、線の横位置を宇宙船の基準に合わせる"""
    g = load(n); g = g - np.round(np.median(g, 0)).astype(np.int64); C = U.Sim(g, 18); C.run(960); s = C.cells(); ax = int(np.ptp(s, 0).argmax()); m = next(m for m in orients() if abs(m[2, ax]) == 1); g = g @ m.T; C = U.Sim(g, 18); C.run(960); s = C.cells(); z = s[:, 2]; c = s[z > z.max() - 24]
    k = canon(c); f = next((i for i in range(20) if canon(SH[Z].at(i)) == k), None)
    if f is None:
        return None
    from logic36_react import groups
    s = s[np.abs(s[:, 2]) < 130]; s = np.concatenate([q for q in groups(s, 9) if np.abs(q[:, 2]).min() <= 40])      # 落ち着いた銃から、遠くの宇宙船を除く
    return s - np.r_[(c.min(0) - SH[Z].at(f).min(0))[:2], 0]


def init():
    for n in GUNS:
        G[n] = prep(n)


def job(a):
    n, dx, dy, tau = a; g = G[n]
    if g is None:
        return a, None
    C = U.Sim(g, 16); C.run(K + tau); s = C.cells(); C.run(T); e = C.cells(); ok = []
    for c in range(15):
        q = V(dx, dy, -D - 40 - c); x = np.concatenate([s, SH[Z].at(0) + q]); S = U.Sim(x, 18); fine = go(S, T); f = np.concatenate([e, SH[Z].at(T) + q])
        if fine and S.m == len(f) and np.array_equal(np.sort(S.cur[:S.m]), np.sort(key(f))):
            ok.append(c)
    return a, ok


if __name__ == "__main__":
    o = sys.argv[1]; L = [tuple(map(int, v.split(","))) for v in sys.argv[2:]]; J = [(n, dx, dy, t) for n in GUNS for dx, dy in sorted(L, key=lambda v: min(map(abs, v))) for t in range(PER)]; R = collections.defaultdict(dict)
    with Pool(int(os.environ.get("NP", 12)), init) as p:
        for (n, dx, dy, t), ok in p.imap_unordered(job, J):
            R[f"{n}|{dx},{dy}"][t] = ok
            if ok:
                print(n, dx, dy, t, ok, flush=True)
    json.dump(R, open(os.path.join(o, os.environ.get("OUT", "side.json")), "w"))
    for k in sorted(R):
        v = R[k]; print(k, "通れる", sum(len(x) for x in v.values() if x) if None not in v.values() else "銃の向きが決まらない", f"/ {PER * 15}、級ごと", np.bincount([c for x in v.values() if x for c in x], minlength=15).tolist())
