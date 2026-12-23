"""3,6/5：大きい機械の、動いている途中の盤面の全体を、素朴なセルの計算で 48 世代進めて、logic36_events.py の 48 世代後と比べる。
素朴な計算：生きたセルの隣 26 マスに 1 ずつ足し、生きたセルは 3 か 6、空きマスは 5 なら、次に生きる。塊・覚えた結果・宇宙船の決まった動きは使わず、このリポジトリのほかの世代計算も使わない。
盤面が大きいので、1 辺 512 マスの区画に分け、区画のまわり 48 マスまでのセルも入れて進め、区画の中だけを数える（48 世代で影響が届くのは 48 マスまでなので、正確）。
比べるもの：セルの数と、全部のセルの座標を混ぜた 64 ビットの数の和 2 種類（足す順番によらない指紋）。
飛び去った宇宙船は、いくらでも増えるので、列の終わりの少し先までで切る。48 世代後も同じ宇宙船までで切る（切った先の宇宙船が何かにぶつかるなら、結果が違ってわかる）。
usage: python -X utf8 logic36_u22_cells.py DIR 置き方 はじめの数,… 世代,世代,…（48 世代の窓の始まり） [壊す]"""
import multiprocessing as mp
import sys
import time

import numba as nb
import numpy as np

BL, NG = 512, 48


@nb.njit(cache=True)
def mix(x, y, z, seed):
    v = (np.uint64(x + (1 << 30)) * np.uint64(0x9E3779B97F4A7C15)) ^ (np.uint64(y + (1 << 30)) * np.uint64(0xC2B2AE3D27D4EB4F) + np.uint64(seed)); v ^= v >> np.uint64(29); v = (v + np.uint64(z + (1 << 30))) * np.uint64(0xBF58476D1CE4E5B9); v ^= v >> np.uint64(32); v *= np.uint64(0x94D049BB133111EB); return v ^ (v >> np.uint64(31))


@nb.njit(cache=True)
def total(rows, st, cnt, cells):
    """塊の一覧の全部のセルの (数, 和 1, 和 2)"""
    n, a, b = 0, np.uint64(0), np.uint64(0)
    for r in range(len(rows)):
        i = rows[r, 0]
        for k in range(st[i], st[i] + cnt[i]):
            x, y, z = cells[k, 0] + rows[r, 1], cells[k, 1] + rows[r, 2], cells[k, 2] + rows[r, 3]; n += 1; a += mix(x, y, z, 1); b += mix(x, y, z, 777)
    return n, a, b


@nb.njit(cache=True)
def life(live, m, n):
    """番号（x, y, z を 14 ビットずつ）の一覧 live の先頭 m 個を n 世代進める"""
    M = 1 << 12
    for g in range(n):
        while M < 40 * m + 64:
            M *= 2
        key = np.full(M, -1, np.int64); num = np.zeros(M, np.int16); used = np.empty(M, np.int64); u = 0; mask = M - 1
        for q in range(m):
            for dx in range(-1, 2):
                for dy in range(-1, 2):
                    for dz in range(-1, 2):
                        k = live[q] + (dx << 28) + (dy << 14) + dz; h = ((k * 0x9E3779B97F4A7C1) >> 20) & mask
                        while key[h] != k and key[h] != -1:
                            h = (h + 1) & mask
                        if key[h] == -1:
                            key[h] = k; used[u] = h; u += 1
                        num[h] += 100 if dx == 0 and dy == 0 and dz == 0 else 1      # 生きているセルは 100 を足しておく
        out = np.empty(u, np.int64); m = 0
        for q in range(u):
            c = num[used[q]]
            if c == 5 or c == 103 or c == 106:
                out[m] = key[used[q]]; m += 1
        live = out
    return live[:m]


@nb.njit(cache=True)
def blocks(rows, st, cnt, cells, bs, be, br, bx, lo, hi):
    """区画 lo〜hi-1 を進めて、(数, 和 1, 和 2, 入れたセルの数)"""
    n, a, b, t = 0, np.uint64(0), np.uint64(0), 0
    for w in range(lo, hi):
        X, Y, Z = bx[w, 0] * BL, bx[w, 1] * BL, bx[w, 2] * BL; m = 0
        for q in range(bs[w], be[w]):
            m += cnt[rows[br[q], 0]]
        live = np.empty(m, np.int64); m = 0
        for q in range(bs[w], be[w]):
            r = br[q]; i = rows[r, 0]
            for k in range(st[i], st[i] + cnt[i]):
                x, y, z = cells[k, 0] + rows[r, 1] - X + NG, cells[k, 1] + rows[r, 2] - Y + NG, cells[k, 2] + rows[r, 3] - Z + NG
                if 0 <= x < BL + 2 * NG and 0 <= y < BL + 2 * NG and 0 <= z < BL + 2 * NG:
                    live[m] = ((x + 200) << 28) | ((y + 200) << 14) | (z + 200); m += 1
        t += m; e = life(live, m, NG)
        for k in e:
            x, y, z = (k >> 28) - 200 - NG, ((k >> 14) & 16383) - 200 - NG, (k & 16383) - 200 - NG
            if 0 <= x < BL and 0 <= y < BL and 0 <= z < BL:
                n += 1; a += mix(x + X, y + Y, z + Z, 1); b += mix(x + X, y + Y, z + Z, 777)
    return n, a, b, t


def split(rows, size):
    """塊ごとに、NG マス広げた箱がかかる区画の一覧を作る：(区画の座標, 区画ごとの始まり, 終わり, 塊の番号)"""
    p = rows[:, 1:]; z = size[rows[:, 0]]; lo, hi = (p - NG) // BL, (p + z + NG) // BL; assert (hi - lo).max() <= 1; K, W = [], []
    for e in range(8):
        d = np.array([e >> 2 & 1, e >> 1 & 1, e & 1]); m = (hi - lo >= d).all(1); u = lo[m] + d; K.append(((u[:, 0] + (1 << 20)) << 42) | ((u[:, 1] + (1 << 20)) << 21) | (u[:, 2] + (1 << 20))); W.append(np.flatnonzero(m))
    K, W = np.concatenate(K), np.concatenate(W); o = np.argsort(K, kind="stable"); K, W = K[o], W[o]; s = np.r_[0, np.flatnonzero(np.diff(K)) + 1]; k = K[s]; return np.c_[k >> 42, (k >> 21) & ((1 << 21) - 1), k & ((1 << 21) - 1)] - (1 << 20), s, np.r_[s[1:], len(K)], W


def work(r):
    return blocks(*A, *r)


def limits(E, TW):
    """線ごとの j の上限：配置の列の終わり（前向き）か、銃の後ろ（後ろ向き）。どの列でもない線は、始まりから 2,000 歩"""
    T = np.asarray(TW[0], np.int64).reshape(-1, 9); out = []
    for l in E.lines:
        o = l.orb; s = o["s"]; j = l.lo + 2000; p = np.array(E.pos(l, l.lo)[1]); m = T[(T[:, 0] == l.ax)]; m = m[(np.abs(p[m[:, 1]] - m[np.arange(len(m)), 4 + m[:, 1]] - 3) < 9) & (np.abs(p[m[:, 2]] - m[np.arange(len(m)), 4 + m[:, 2]] - 3) < 9)]
        for a, u, v, d, *q, lo, hi in m.tolist():
            end = q[a] + d * (min(hi, 10**8) if d == s else lo); j = max(j, 5 * ((s * end - l.x0) // 15) + 5) if abs(end) < 10**7 else j
        out.append(j)
    return np.array(out)


if __name__ == "__main__":
    import logic36_r110 as R
    from logic36_events import Events
    from logic36_layout_proof import settle
    from logic36_logic import read_layout
    from logic36_u22 import build
    from logic36_whole import cull_table
    o, path, n0, G0 = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3].split(",")], sorted(int(x) for x in sys.argv[4].split(",")); R.init(o); D = settle(read_layout(path)); t0 = time.time(); sec = lambda: round(time.time() - t0); b, x, T0, G, ev = build(o, D, n0, lambda *a, **k: None); E = Events(x, b); TW = cull_table(o, D, G, ev); print("はじめの形", len(x), "塊", sec(), "秒", flush=True)
    for g in G0:
        assert g % 4 == 0; E.run(g // 4); jm = limits(E, TW); r0 = E.rows(jmax=jm); nl = len(E.lines); w0 = E.work; E.run((g + NG) // 4); jm = np.r_[jm + NG // 4, limits(E, TW)[nl:]]; r1 = E.rows(jmax=jm); b.table(); cells = np.concatenate([s.astype(np.int64) for s in b.shape]); st = np.cumsum(b.cnt) - b.cnt; want = total(r1, st, b.cnt, cells); have = total(r0, st, b.cnt, cells)
        if len(sys.argv) > 5:                                               # 試験：1 隻だけ 1 マスずらして、違いが見つかるか
            r0 = r0.copy(); r0[len(r0) // 3, 1] += 1
        bx, bs, be, br = split(r0, b.size); A = (r0, st, b.cnt, cells, bs, be, br, bx); print("世代", g, "塊", len(r0), "セル", have[0], "区画", len(bx), "この 48 世代の変化", E.work - w0, sec(), "秒", flush=True); c = np.linspace(0, len(bx), 241).astype(int); parts = []
        blocks(*A, 0, 1)                                                    # 先に翻訳しておく
        with mp.get_context("fork").Pool(4) as p:
            for i, q in enumerate(p.imap_unordered(work, [(int(u), int(v)) for u, v in zip(c, c[1:]) if u < v])):
                parts.append(q)
                if i % 60 == 59:
                    print("  区画の計算", i + 1, "/ 240", sec(), "秒", flush=True)
        got = (sum(int(q[0]) for q in parts), sum(int(q[1]) for q in parts) % (1 << 64), sum(int(q[2]) for q in parts) % (1 << 64)); want = tuple(int(v) for v in want); print("世代", g, "→", g + NG, "素朴な計算のセル", got[0], "速い計算のセル", want[0], "指紋", *(f"{v:016x}" for v in got[1:]), "★ 盤面の全体が一致" if got == want else f"★★ 違う {[f'{v:016x}' for v in want[1:]]}", sec(), "秒", flush=True)
