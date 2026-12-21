"""3,6/5：動いている銃に宇宙船を 1 隻当て、「銃がずれた位置で元どおり動き続ける」反応を探す。
銃がずれれば、銃の出す宇宙船の線もずれる（新しい線、または同じ線で級の余りが違う宇宙船）。これまでの壁（宇宙船は元からある線にしか出ない）を越えられる。
GPU：64³ の箱で 240 世代。最後の盤面の芯のまわりを、銃だけの盤面を位相 48 通り × ずれ (±S)³ 通り動かしたものと比べる。
見つかったものは CPU が端のない空間で確かめる。出力は要約だけ。usage: python -X utf8 logic36_gunshift.py DIR 銃.rle3 [秒]"""
import collections
import itertools
import json
import os
import sys
import time
from multiprocessing import Pool

from logic36_react import NB27, sim                                     # スレッド数の設定のため numpy より先
import numpy as np

from logic36 import load, run
from logic36_gunhit import phases
from logic36_three import AX, DA, FH, FL, FR, N, Gpu

PER, GEN, BATCH, S = 48, 240, 4096, 4


def verify(a):
    """端のない空間で：銃（位相 ph）と宇宙船を 360 世代動かし、芯のまわりがずれた銃と一致するか。戻り値 (ずれ, 位相) か None"""
    name, jj, ph, t, lo, hi = a; g = load(name); jj = np.array(jj).reshape(-1, 4); c = (g.min(0) + g.max(0)) // 2; s = run(g, 480 + ph) - c + N // 2
    e = run(np.unique(np.concatenate([s] + [FR[x[0], 0] + x[1:] for x in jj]), axis=0), 360); s2 = run(s, 360); lo, hi = np.array(lo) - 4, np.array(hi) + 4
    win = lambda x: {tuple(v) for v in x[((x >= lo) & (x <= hi)).all(1)].tolist()}; got = win(e)
    for p in range(PER):
        if win(s2 + t) == got:
            return t, p
        s2 = run(s2, 1)
    return None


if __name__ == "__main__":
    o, name = sys.argv[1], sys.argv[2]; lim = float(sys.argv[3]) if len(sys.argv) > 3 else 1e9
    P = phases(name); g = Gpu(BATCH); G = g.G; WG = max(map(len, P)); GC = np.array([np.concatenate([p, np.repeat(p[:1], WG - len(p), 0)]) for p in P])
    allc = np.concatenate(P); near = allc[(np.abs(allc - N // 2) <= 12).all(1)]; glo, ghi = near.min(0), near.max(0)
    lo, hi = np.maximum(glo - S - 2, N // 2 - 15), np.minimum(ghi + S + 2, N // 2 + 15); nx, ny = hi[:2] - lo[:2] + 1
    zm = np.uint64(sum(1 << z for z in range(lo[2], hi[2] + 1))); mix = np.random.default_rng(9).integers(1, 2**63, nx * ny, dtype=np.uint64) | np.uint64(1)
    hsh = lambda v: (((v ^ (v >> np.uint64(29))) * mix) ^ (v >> np.uint64(17)) * np.roll(mix, 1)).sum(-1)

    def final():
        G._chk(G.cu.cuMemcpyDtoH_v2(g.buf.ctypes.data, g.w[0].value, g.nw * 8), "DtoH")
        return hsh((g.buf.reshape(BATCH, N, N)[:, lo[0]:hi[0] + 1, lo[1]:hi[1] + 1] & zm).reshape(BATCH, -1))
    g.run(GC, 0); h0 = final()[:PER]; g.run(GC, GEN); good = np.flatnonzero(final()[:PER] == h0)
    shifts = np.array(list(itertools.product(range(-S, S + 1), repeat=3))); RH = {}
    for p in good:                                                       # 銃だけの盤面を、ずらして同じハッシュにする
        c = P[p][None] + shifts[:, None]; w = np.zeros((len(shifts), nx * ny), np.uint64)
        k = ((c >= lo) & (c <= hi)).all(2); i, j = np.nonzero(k); cc = c[i, j]
        np.bitwise_or.at(w, (i, (cc[:, 0] - lo[0]) * ny + cc[:, 1] - lo[1]), np.uint64(1) << cc[:, 2].astype(np.uint64))
        for t, v in zip(shifts, hsh(w)):
            RH.setdefault(int(v), (tuple(int(x) for x in t), int(p)))
    if os.environ.get("CHECK"):                                          # 対照：わざとずらした銃が、そのずれで見つかるか
        t = np.array([1, -2, 3]); g.run(GC + t, GEN); f = final()[:PER]; print("対照", collections.Counter(str(RH.get(int(v), ("なし",))[0]) for v in f[good]).most_common(3)); sys.exit()
    J = []
    for d in range(6):
        lat = [i for i in range(3) if i != AX[d]]; sl, sh = FL[d].min(0), FH[d].max(0); R = [range(int(glo[i] - sh[i]) - 2, int(ghi[i] - sl[i]) + 3) for i in lat]
        for z in range(15):
            for u in itertools.product(*R):
                q = np.zeros(3, np.int64); q[lat] = u; q[AX[d]] = 2 - FL[d, 0][AX[d]] + z if DA[d].sum() > 0 else N - 3 - FH[d, 0][AX[d]] - z; J.append((d, *q))
    J = np.array(J, np.int64); J = J[((FL[J[:, 0], 0] + J[:, 1:] >= 2) & (FH[J[:, 0], 0] + J[:, 1:] <= N - 3)).all(1)]
    TWO = bool(os.environ.get("TWO")); rng = np.random.default_rng(7); W0 = FR.shape[2]
    if TWO:
        J = np.repeat(J, 4, 0)
    order = np.random.default_rng(0).permutation(len(J) * PER); cnt = collections.Counter(); hits = []; t0 = time.time()
    print(name, f"当て方 {len(order):,}、使う位相 {len(good)}、比べる盤面 {len(RH):,}", flush=True)
    for a in range(0, len(order), BATCH):
        if time.time() - t0 > lim:
            break
        j = J[order[a:a + BATCH] // PER]; ph = order[a:a + BATCH] % PER; sc = FR[j[:, 0], 0] + j[:, None, 1:]; far = np.isin(ph, good)
        if TWO:                                                          # 2 隻目：無作為の当て方。1 隻目と離れているものだけ
            j2 = J[rng.integers(len(J), size=len(j))]; s2 = FR[j2[:, 0], 0] + j2[:, None, 1:]; sc = np.concatenate([sc, s2], 1); j = np.concatenate([j, j2], 1)
            l1, h1, l2, h2 = sc[:, :W0].min(1), sc[:, :W0].max(1), s2.min(1), s2.max(1); far &= ((l2 - h1 >= 5) | (l1 - h2 >= 5)).any(1)
        for p in np.unique(ph[far]):
            w = np.flatnonzero(ph == p); b = np.zeros((N + 10,) * 3, bool); b[tuple((P[p] + 5).T)] = True
            for x in range(3):
                for _ in range(2):
                    b |= np.roll(b, 1, x) | np.roll(b, -1, x)
            far[w] = ~b[tuple(np.moveaxis(sc[w] + 5, -1, 0))].any(1)
        j, ph, sc = j[far], ph[far], sc[far]; n = len(j); g.run(np.concatenate([GC[ph], sc], 1), GEN); f = final()[:n]; cnt["試した"] += n
        for i, v in enumerate(f.tolist()):
            r = RH.get(v)
            if r:
                cnt["そのまま戻る" if r[0] == (0, 0, 0) else "ずれて戻る"] += 1
                if r[0] != (0, 0, 0):  # noqa
                    hits.append((j[i].tolist(), int(ph[i]), r[0]))
    print(f"{time.time() - t0:.0f} 秒", dict(cnt), flush=True)
    ver = []
    with Pool(10) as p:
        for h, r in zip(hits[:3000], p.imap(verify, [(name, jj, ph, np.array(t), lo.tolist(), hi.tolist()) for jj, ph, t in hits[:3000]], 4)):
            if r:
                ver.append(h + (r[1],))
    c = collections.Counter(tuple(v[2]) for v in ver)
    print("CPU でも確かめた「ずれて戻る」", len(ver), "/", min(len(hits), 3000), "ずれの種類", dict(c.most_common(12)), flush=True)
    json.dump({"name": name, "count": dict(cnt), "hits": hits, "verified": ver}, open(os.path.join(o, "gunshift%s_" % ("2" if TWO else "") + name[:-5] + ".json"), "w"))
