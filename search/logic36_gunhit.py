"""3,6/5：動いている銃に宇宙船を 1 隻当て、「銃が元の周期の動きに戻り、かつ銃と宇宙船の元の線の外へ何かが出る」反応を総当たりで探す。
GPU：64³ の箱。最後の盤面の芯のまわりが銃だけのときのどれかの位相と同じなら「銃が戻った」。出口は logic36_three.py と同じ方法で見る。
当て方：6 方向 × 銃の位相 48 × 宇宙船の位置 15（宇宙船の位相 0 から）× 横のずれ全部。
usage: python -X utf8 logic36_gunhit.py DIR runs/の銃.rle3 [秒]"""
import collections
import ctypes as C
import itertools
import json
import os
import sys
import time
from multiprocessing import Pool

from logic36_react import NB27, TAB, groups, line, sim                    # スレッド数の設定のため numpy より先
import numpy as np

from logic36 import canon, key, load, run, unkey
from logic36_circuit import DD, SH
from logic36_three import AX, DA, FH, FL, FR, N, Gpu, exits

PER, GEN, BATCH = 48, 240, 4096


def phases(name):
    """銃だけを 480 世代動かし、位相ごとに、芯の中心を箱の中心に置いた盤面（箱の中だけ）を返す"""
    g = load(name); c = (g.min(0) + g.max(0)) // 2; s = run(g, 480); out = []
    for _ in range(PER):
        k = s - c + N // 2; out.append(k[((k >= 1) & (k <= N - 2)).all(1)]); s = run(s, 1)
    return out


def lines(cells, T=200):
    """端のない空間で T 世代動かし、離れた宇宙船の線と、それ以外のセルを返す"""
    k = sim(np.sort(key(np.asarray(cells, np.int64))), T, NB27, 2000); L, rest = [], []
    if not len(k):
        return None, rest                                                # 全部消えたか、セルが多すぎて打ち切り
    for g in groups(unkey(k)) if len(k) else []:
        e = TAB.get(canon(g))
        if e:
            L.append(line(e[0], T - e[1], g.min(0) - e[2]))
        else:
            rest += g.tolist()
    return L, rest


def side(l):
    x = [abs(v) for v in l[0]].index(1); return x, tuple(l[2][i] for i in range(3) if i != x)


def check(a):
    gun, ship, own, old = a; L, rest = lines(np.unique(np.concatenate([gun, ship]), axis=0)); new = []
    if L is None:
        return [["消滅か打ち切り", 0, None]]
    for l in L:
        if (tuple(l[0]), side(l)) in old:
            continue
        x = side(l)[0]; same = side(l) == side(own); r = (l[2][x] - own[2][x]) * own[0][x] % 3 if same else None
        new.append([("新しい線" if not same else "当てた線・同じ向き" if l[0] == list(own[0]) else "当てた線・逆向き"), r, l])
    return new


if __name__ == "__main__":
    o, name = sys.argv[1], sys.argv[2]; lim = float(sys.argv[3]) if len(sys.argv) > 3 else 1e9
    P = phases(name); g = Gpu(BATCH); G = g.G; WG = max(map(len, P)); GC = np.array([np.concatenate([p, np.repeat(p[:1], WG - len(p), 0)]) for p in P])
    a0, a1 = N // 2 - 10, N // 2 + 11; zm = np.uint64(sum(1 << z for z in range(a0, a1))); mix = np.random.default_rng(9).integers(1, 2**63, (a1 - a0) ** 2, dtype=np.uint64) | np.uint64(1)

    def final():
        """最後の盤面の、芯から 10 マス以内だけのハッシュ（箱の壁に残るかけらの影響を受けない）"""
        G._chk(G.cu.cuMemcpyDtoH_v2(g.buf.ctypes.data, g.w[0].value, g.nw * 8), "DtoH"); v = (g.buf.reshape(BATCH, N, N)[:, a0:a1, a0:a1] & zm).reshape(BATCH, -1)
        return (((v ^ (v >> np.uint64(29))) * mix) ^ (v >> np.uint64(17)) * np.roll(mix, 1)).sum(1)
    g.run(GC, 0); ref = final()[:PER]; tr = g.run(GC, GEN); s, c = exits(tr); good = np.flatnonzero(final()[:PER] == ref)       # 切り取った端のかけらで壊れる位相は使わない
    assert len(good) > 40 and len(set(ref.tolist())) == PER and GEN % PER == 0; k = np.isin(s, good); s, c = s[k], c[k]; base = np.zeros((N, N, N), bool); base[tuple(c.T)] = True
    i = np.argwhere(base); msk = base.copy()                             # 銃だけで出る場所（1 マス広げる）
    for d in itertools.product((-1, 0, 1), repeat=3):
        msk[tuple(np.clip(i + d, 0, N - 1).T)] = True
    allc = np.concatenate(P); near = allc[(np.abs(allc - N // 2) <= 12).all(1)]; glo, ghi = near.min(0), near.max(0); J = []
    for d in range(6):                                                   # 宇宙船の位相 0 の枠を、箱の端の近くに置く
        lat = [i for i in range(3) if i != AX[d]]; sl, sh = FL[d].min(0), FH[d].max(0); R = [range(int(glo[i] - sh[i]) - 2, int(ghi[i] - sl[i]) + 3) for i in lat]
        for z in range(15):
            for u in itertools.product(*R):
                q = np.zeros(3, np.int64); q[lat] = u; q[AX[d]] = 2 - FL[d, 0][AX[d]] + z if DA[d].sum() > 0 else N - 3 - FH[d, 0][AX[d]] - z; J.append((d, *q))
    J = np.array(J, np.int64); ok = ((FL[J[:, 0], 0] + J[:, 1:] >= 2) & (FH[J[:, 0], 0] + J[:, 1:] <= N - 3)).all(1); J = J[ok]
    print(name, "芯の外枠", (ghi - glo + 1).tolist(), f"当て方 {len(J) * PER:,}", "使う位相", f"{len(good)}", flush=True)
    order = np.random.default_rng(0).permutation(len(J) * PER); cnt = collections.Counter(); hits = []; t0 = time.time()
    for a in range(0, len(order), BATCH):
        if time.time() - t0 > lim:
            break
        j = J[order[a:a + BATCH] // PER]; ph = order[a:a + BATCH] % PER; sc = FR[j[:, 0], 0] + j[:, None, 1:]; gc = GC[ph]
        far = np.isin(ph, good)                                      # はじめから銃の宇宙船と重なるものは除く
        for p in np.unique(ph):
            w = np.flatnonzero(ph == p); b = np.zeros((N + 10,) * 3, bool); b[tuple((P[p] + 5).T)] = True
            b2 = b.copy()
            for x in range(3):
                b2 |= np.roll(b2, 1, x) | np.roll(b2, -1, x); b2 |= np.roll(b2, 1, x) | np.roll(b2, -1, x)
            far[w] = ~b2[tuple(np.moveaxis(sc[w] + 5, -1, 0))].any(1)
        j, ph, sc, gc = j[far], ph[far], sc[far], gc[far]; n = len(j); tr = g.run(np.concatenate([gc, sc], 1), GEN); s, c = exits(tr); f = final()[:n]
        own = np.zeros(len(s), bool); d = j[s, 0]; r = np.arange(len(s)); inl = (c >= FL[d].min(1) + j[s, 1:] - 1) & (c <= FH[d].max(1) + j[s, 1:] + 1); inl[r, AX[d]] = True; own = inl.all(1)
        back = np.isin(f, ref); m = np.bincount(s[~own & ~msk[tuple(c.T)]], minlength=n) >= 4
        w = DA[j[s, 0]].sum(1); e = c[r, AX[d]]; rev = np.bincount(s[own & ((e < 2) == (w > 0)) & ((e < 2) | (e > N - 3))], minlength=n) >= 4
        cnt["試した"] += n; smp = np.random.default_rng(a).random(n) < 0.006
        for x, y, z in zip(back, m, rev):
            cnt["銃が戻る" if x else "銃が戻らない", "新しい出口" if y else "-", "逆向きに返る" if z else "-"] += 1
        hits += [(*map(int, j[i]), int(ph[i]), bool(m[i]), bool(rev[i]), bool(back[i])) for i in np.flatnonzero(m | (back & smp) | (back & rev & (np.arange(n) % 5 == 0)))]
        if a // BATCH % 100 == 0:
            print(f"{time.time() - t0:.0f} 秒", dict(cnt), flush=True)
    print(f"{time.time() - t0:.0f} 秒"); [print(v, k) for k, v in cnt.most_common()]
    np.save(os.path.join(o, "gunhit_" + name[:-5] + ".npy"), np.array(hits, np.int64)); C2 = collections.Counter(); ex = {}
    OLD = {(tuple(l[0]), side(l)) for p in P for l in lines(p, 200)[0] or []}; print("銃だけの線", sorted(OLD)); assert OLD
    sel = ([x for x in hits if x[7] and x[5]] + [x for x in hits if x[7] and not x[5]][:20000] + [x for x in hits if not x[7]][:2000])      # 銃が戻るものを先に、戻らないものは 2,000 件まで CPU で確かめる
    with Pool(8) as p:
        for x, r in zip(sel, p.imap(check, [(P[x[4]], FR[x[0], 0] + np.array(x[1:4]), (DD[x[0]], 0, x[1:4]), OLD) for x in sel], 20)):
            k = "銃が%s " % ("戻る" if x[7] else "戻らない") + str(sorted((v[0], v[1]) for v in r)[:4]); C2[k] += 1; ex.setdefault(k, (x, r))
    for k, v in C2.most_common(25):
        print(v, k)
    json.dump(ex, open(os.path.join(o, "gunhit_" + name[:-5] + ".json"), "w"), ensure_ascii=False)
