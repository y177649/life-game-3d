"""3,6/5：銃の出す線へ、別の銃の宇宙船を「合流」させられるかを総当たりで調べる。
+1 には同じ線・同じ向きに級の余り（3 で割った余り）が違う宇宙船が 2 種類いる。1 台の銃の線は余りが 1 つなので、
2 台目の銃（位置を 1 マスずらせば余りは自由）の宇宙船を、1 台目の銃の線へ入れる反応を探す。
当て方：銃の出す線ごとに、同じ横位置で、後ろから同じ向き・前から逆向きの宇宙船 1 隻 × 級 15 × 銃の位相 48。
成功：銃が元の動き（どれかの位相）に戻り、銃の線・同じ向きに、銃の宇宙船と余りの違う宇宙船が出る。
usage: python -X utf8 logic36_merge.py 銃.rle3 [銃.rle3 ...]   出力は要約だけ"""
import collections
import os
import sys
from multiprocessing import Pool

from logic36_react import NB27, TAB, groups, line, sim                    # スレッド数の設定のため numpy より先
import numpy as np

from logic36 import canon, key, load, run, unkey
from logic36_circuit import SH

T, CAP, PER = 300, 1100, int(os.environ.get("PER", 48))                                           # sim の表は 32,768 マス。CAP×27 がこれを超えると埋まって終わらない


def lines_of(cells, cen, T=T, R=36, step=25):
    """端のない空間で T 世代。step 世代ごとに、芯から R マスより遠い宇宙船を線として記録して盤から除く（表があふれないように）"""
    k = np.sort(key(np.asarray(cells, np.int64))); L = []; t = 0
    while t < T:
        n = min(step, T - t); k = sim(k, n, NB27, CAP); t += n
        if not len(k):
            return None, None
        c = unkey(k); keep = []
        for g in groups(c):
            e = TAB.get(canon(g)) if np.abs(g - cen).max(1).min() > R or t == T else None
            if e:
                L.append(line(e[0], t - e[1], g.min(0) - e[2]))
                if t < T:
                    continue
            keep.append(g)
        c = np.concatenate(keep) if keep else c[:0]; k = np.sort(key(c))
    return L, c


def side(l):
    x = [abs(v) for v in l[0]].index(1); return x, tuple(l[2][i] for i in range(3) if i != x)


def win(c, lo, hi):
    return frozenset(map(tuple, c[((c >= lo) & (c <= hi)).all(1)].tolist()))


def job(a):
    gun, ship, own, inc, cen, lo, hi, refs = a
    L, c = lines_of(np.concatenate([gun, ship]), cen)
    if L is None:
        return None
    x = side(own)[0]; S = [l for l in L if side(l) == side(own) and l[0] == own[0]]
    res = sorted({(l[2][x] - own[2][x]) * own[0][x] % 3 for l in S})
    rin = sorted({(l[2][x] - inc[2][x]) * inc[0][x] % 3 for l in S})       # 入ってきた宇宙船の線から見た余り
    return res, rin, win(c, lo, hi) in refs


if __name__ == "__main__":
    pool = Pool(int(os.environ.get("NPROC", 8)))
    for name in sys.argv[1:]:
        g0 = load(name); cen = (g0.min(0) + g0.max(0)) // 2; g = run(g0, 480)
        core = g[np.abs(g - cen).max(1) <= 22]; lo, hi = core.min(0) - 3, core.max(0) + 3   # 芯（撃ち出した宇宙船の列は除く）
        G = [g]
        for _ in range(PER - 1):
            G.append(run(G[-1], 1))
        G = [np.concatenate([q for q in groups(h) if np.abs(q - cen).max(1).min() <= 36]) for h in G]   # 遠くの宇宙船ははじめから除く
        refs = {win(lines_of(G[p], cen)[1], lo, hi) for p in range(PER)}                # 銃だけで T 世代後の芯のまわり（全位相）
        L, _ = lines_of(G[0], cen)
        own_lines = {}
        for l in L:
            own_lines.setdefault((tuple(l[0]), side(l)), l)
        tot = collections.Counter(); hits = []
        for own in own_lines.values():
            d = np.array(own[0]); x = side(own)[0]; sg = d[x]
            back = int(((cen - core) @ d).max()); front = int(((core - cen) @ d).max())
            jobs, meta = [], []
            for way in ("後ろから", "前から"):
                dd = d if way == "後ろから" else -d
                fr = SH[tuple(int(v) for v in dd)].frames[0]
                for k in range(15):
                    a = int(cen @ d) - back - 14 - k if way == "後ろから" else int(cen @ d) + front + 6 + k
                    q = np.array(own[2]); q[x] = a * sg
                    ship = fr + q; inc = line([int(v) for v in dd], 0, q)
                    for p in range(PER):
                        jobs.append((G[p], ship, own, inc, cen, lo, hi, refs)); meta.append((way, k, p))
            for (way, k, p), r in zip(meta, pool.map(job, jobs, chunksize=16)):
                if r is None:
                    tot[way + "・消滅か打ち切り"] += 1; continue
                res, rin, ok = r; tot[way + ("・銃が戻る" if ok else "・銃が壊れる")] += 1
                if ok and any(v != 0 for v in res):
                    hits.append((way, k % 3, tuple(res), tuple(rin)))
        print(os.path.basename(name), "線", len(own_lines), dict(tot), "合流（余りが違う宇宙船が銃の線に出て、銃も戻る）", len(hits), dict(collections.Counter(hits)), flush=True)
