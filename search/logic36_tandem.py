"""3,6/5：周期 80 の銃を同じ線の上に縦に 2 台並べ（間隔 d × 時刻のずれ φ の総当たり）、上へ出る列に級の余りが 2 種類以上まざるものを探す。
後ろを静物（2×2×1、横のずれ × 向き × 距離）にすると、銃の後ろ向きの列を跳ね返して使う形も調べる。
usage: python -X utf8 logic36_tandem.py DIR gun|still [dmin dmax]"""
import collections
import json
import os
import sys
from multiprocessing import Pool

from logic36_react import TAB, groups, line                              # スレッド数の設定のため numpy より先
import numpy as np

from logic36 import Z, canon, key, load, orients, run, unkey
from logic36_machine import NB27, _run

G = []; fast = lambda k, n: _run(k, n, NB27, (1 << 18) - 1)                # 表に余裕を持たせる（足りないと終わらない）


def prep(name="gun_3-6-5_p80_min48.rle3", per=80):
    """銃を +z・-z へ撃つ向きにし、軸を宇宙船の線に合わせる。時刻 0〜per-1 の芯（飛び去った宇宙船を除く）"""
    from logic36_circuit import SH, V
    g = load(name); g = g - np.round(np.median(g, 0)).astype(np.int64); s = run(g, 800); ax = int(np.ptp(s, 0).argmax()); m = next(m for m in orients() if abs(m[2, ax]) == 1); s = s @ m.T
    c = run(s[np.abs(s).max(1) < 60], 400); L = [(e[0], g2.min(0) - e[2]) for g2 in groups(c[np.abs(c[:, 2]) > 80]) for e in [TAB.get(canon(g2))] if e]
    o = next(v for d, v in L if tuple(d) == Z); s = s - V(o[0], o[1], 0); out = []
    for _ in range(per):
        out.append(np.concatenate([q for q in groups(s[np.abs(s[:, 2]) < 120]) if np.abs(q[:, 2]).min() <= 22])); s = run(s[np.abs(s[:, 2]) < 400], 1)
    return out


def init():
    G.extend(prep())


def flow(c, lo, hi, T=2080, keep=480, per=240):
    """T 世代動かし、上下へ出た宇宙船を記録して除く。戻り値：(上へ出た列の {級: 隻数}, 終わりの keep 世代がくり返すか, 下へ出た数)"""
    k = key(c); up = []; dn = 0; snap = {}; t = 0; bad = 0
    while t < T:
        k = fast(k, 10); k = fast(k, 10) if len(k) < 5000 else k; t += 20; c = unkey(k)
        if len(c) > 6000 or not len(c):
            return None
        if t % 40 == 0:
            f = (c[:, 2] > hi) | (c[:, 2] < lo)
            if f.any():
                out = []
                for q in groups(c):
                    if q[:, 2].min() > hi or q[:, 2].max() < lo:
                        e = TAB.get(canon(q))
                        if e is None:
                            bad += 1; out.append(q); continue
                        l = line(e[0], t - e[1], q.min(0) - e[2])
                        if tuple(l[0]) == Z and q[:, 2].min() > hi:
                            up.append((t, tuple(int(v) for v in l[2][:2]), int(l[2][2]) % 15))
                        else:
                            dn += t > T - keep
                    else:
                        out.append(q)
                c = np.concatenate(out) if out else c[:0]; k = key(c)
        if t in (T - keep, T):
            snap[t] = {tuple(v) for v in c.tolist()}
    return collections.Counter((x, z) for t, x, z in up if t > T - keep), snap[T] == snap[T - keep], dn


def job(a):
    kind, p = a
    if kind == "gun":
        d, ph = p; c = np.concatenate([G[0], G[ph] - [0, 0, d]]); lo = -d - 90
    else:
        s, d = p; c = np.concatenate([G[0], np.array(s) - [0, 0, d]]); lo = -d - 90
    u = np.unique(c, axis=0)
    if len(u) != len(c):
        return a, None
    return a, flow(c, lo, 90)


def stills():
    B = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]]); S = set()
    for m in orients():
        b = B @ m.T; b = b - b.min(0); S.add(tuple(map(tuple, sorted(b.tolist()))))
    return [tuple((x + dx, y + dy, z) for x, y, z in s) for s in sorted(S) for dx in range(-7, 13) for dy in range(-7, 13)]


if __name__ == "__main__":
    o, kind = sys.argv[1:3]; lo, hi = (int(v) for v in sys.argv[3:5]) if len(sys.argv) > 4 else (24, 125)
    J = [("gun", (d, ph)) for d in range(lo, hi) for ph in range(80)] if kind == "gun" else [("still", (s, d)) for s in stills() for d in range(lo, hi)]
    n = collections.Counter(); H = []
    with Pool(int(os.environ.get("NP", 10)), init) as pool:
        for a, r in pool.imap_unordered(job, J, 8):
            n["計"] += 1
            if n["計"] % 800 == 0:
                print(n["計"], "/", len(J), "当たり", len(H), flush=True)
            if r is None:
                n["だめ"] += 1; continue
            up, per, dn = r; res = {z % 3 for _, z in up}; n[("くり返す" if per else "くり返さない"), len(res)] += 1
            if per and len(res) > 1:
                H.append([a, [[list(x), z, m] for (x, z), m in up.items()], dn])
                if len(H) <= 12:
                    print(a[1] if kind == "gun" else a[1], dict(up), "下へ", dn, flush=True)
    json.dump(H, open(os.path.join(o, f"tandem_{kind}.json"), "w")); print(kind, dict(n), "余りが 2 種類以上", len(H), flush=True)
