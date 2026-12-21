"""3,6/5：2 列の静物（2×2×1）の「高さがそろったか」を 1 隻の宇宙船で調べる反応を探す。
条件：A だけ・B だけなら宇宙船はそのまま通り抜けて何も変えない。A と B が同じ高さなら、下向きの宇宙船が返り、
2 つの静物の高さの差は 0 のまま。さらに高さの差が ±30・±60 のときは、何も返らず静物も変わらないこと。
出力は短い要約だけ（詳細は DIR/pair.json）。usage: python -X utf8 logic36_pair.py DIR [R]"""
import json
import os
import sys
import time
from multiprocessing import Pool

from logic36_react import NB27, classify, line, sim                       # スレッド数の設定のため numpy より先
import numpy as np

from logic36 import Z, key
from logic36_circuit import SH, V

BLK = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], np.int64)
F0 = SH[Z].at(0); LO, HI = F0.min(0), F0.max(0); TOP = int(HI[2])


def ship(dx, dy, k):
    return F0 + [dx, dy, -TOP - 4 - k]


def outcome(blocks, dx, dy, k, T=160):
    """戻り値：(上へ行く宇宙船, 下へ行く宇宙船, 静物) か None"""
    s = ship(dx, dy, k); r = classify([*blocks, s], T)
    if r is None:
        return None
    return [l for l in r[0] if l[0][2] == 1], [l for l in r[0] if l[0][2] == -1], r[1]


def passes(blocks, dx, dy, k, T=160):
    r = outcome(blocks, dx, dy, k, T); own = line(Z, 0, V(dx, dy, -TOP - 4 - k))
    return r is not None and r[0] == [own] and not r[1] and cellset(r[2]) == cellset(blocks)


def cellset(groups):
    return {tuple(map(int, c)) for g in groups for c in g}


def lanes(sx, sy):
    xs = range(min(0, sx) - int(HI[0]) - 2, max(1, sx + 1) - int(LO[0]) + 3); ys = range(min(0, sy) - int(HI[1]) - 2, max(1, sy + 1) - int(LO[1]) + 3)
    return [(x, y) for x in xs for y in ys]


def job(c):
    sx, sy = c; A, B = BLK, BLK + [sx, sy, 0]; pair = np.concatenate([A, B]); out = []
    if not np.array_equal(sim(np.sort(key(pair)), 2, NB27, 99), np.sort(key(pair))):
        return c, None
    for dx, dy in lanes(sx, sy):
        for k in range(15):
            r = outcome([A, B], dx, dy, k)
            if r is None or not r[1] or not r[2]:
                continue
            got = cellset(r[2]); dz = min(c[2] for c in got)                  # 2 つとも同じだけ動いたなら、高さの差は変わらない
            if got != cellset([A + [0, 0, dz], B + [0, 0, dz]]):
                continue
            mn = [(0, 0, dz)]
            sp = passes([A], dx, dy, k) and passes([B], dx, dy, k)
            ok = sp and all(passes([A, B + [0, 0, d]], dx, dy, k, 260) for d in (30, -30, 60, -60))
            out.append([sx, sy, dx, dy, k, len(r[0]), len(r[1]), int(mn[0][2]), sp, ok])
    return c, out


if __name__ == "__main__":
    o = sys.argv[1]; R = int(sys.argv[2]) if len(sys.argv) > 2 else 10; t0 = time.time()
    C = [(x, y) for x in range(-R, R + 1) for y in range(-R, R + 1) if max(abs(x), abs(y)) >= 2 and (y > 0 or (y == 0 and x > 0))]
    res, bad, n = [], 0, 0
    with Pool(10) as p:
        for c, out in p.imap_unordered(job, C):
            n += 1; bad += out is None; res += out or []
            if n % 40 == 0:
                print(f"{time.time() - t0:.0f} 秒 {n}/{len(C)} 候補 {len(res)} 完全 {sum(r[-1] for r in res)}", flush=True)
    json.dump(res, open(os.path.join(o, "pair.json"), "w"))
    good = [r for r in res if r[-1]]
    print(f"終わり {time.time() - t0:.0f} 秒。並べ方 {len(C)}（不安定 {bad}）、同じ高さで返るもの {len(res)}、うち 1 つずつなら通り抜けるもの {sum(r[-2] for r in res)}、±30・±60 でも乱さないもの {len(good)}")
    for r in (good or res)[:8]:
        print("B=(%d,%d) 線=(%d,%d) 級%d 上%d 下%d 静物の移動%d 単独で通る%s 完全%s" % tuple(r))
