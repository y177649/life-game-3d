"""3,6/5：配置から作ったはじめの形を、logic36_events.py で、止まった合図まで計算する（近似なし）。万能機械 U22 のような大きい機械のためのもの。
はじめの形は logic36_whole.py と同じ。飛んでいる途中の宇宙船は、セルに直さず、形の番号と位置だけで持つ。
配置と論理の計算は、はじめの形を作ることと、答えを比べることにだけ使う。途中の計算は、セルの位置関係だけで進む。
usage: python -X utf8 logic36_u22.py DIR 置き方 はじめの数,… コマの数 記録.json [照合の間隔（世代、既定 = 1 コマの 1/4）]"""
import json
import sys
import time

import numpy as np

try:
    import resource                                                         # Windows にはない（使ったメモリを書くだけ）
except ImportError:
    resource = None

import logic36_r110 as R
from logic36 import GP, P
from logic36_circuit import SH
from logic36_cluster import Board
from logic36_compare import HIT
from logic36_compile import module
from logic36_events import Events, Line
from logic36_events_check import Count
from logic36_layout_proof import settle
from logic36_logic import halt_wait, read_layout, simulate
from logic36_whole import at, start


def ship_rows(E_whole, D, T, n, S):
    """列 n の枠 S（配列）の宇宙船の、時刻 T での (形, 位置)。logic36_whole.at と同じ形（同じ所で、at のセルと比べて確かめる）"""
    d, t, q = D["L"][n]; k = T - t - GP * np.asarray(S, np.int64); u, r = np.divmod(k, P); out = np.zeros((len(k), 4), np.int64)
    for x in np.unique(r).tolist():
        i, p = E_whole(SH[d].at(int(x))); m = r == x; out[m, 0] = i; out[m, 1:] = p + np.asarray(q) + 15 * u[m, None] * np.array(d)
    return out


def whole(b, c):
    """セル c を、離れた火花も含めて 1 つの形として登録する：(形, 位置)。Events.whole と同じ"""
    c = np.asarray(c, np.int64); q = c.min(0); x = c - q; x = x[np.lexsort(x.T[::-1])]; key = x.astype(np.int16).tobytes(); k = b.ids.get(key)
    if k is None:
        k = b.ids[key] = len(b.shape); b.shape.append(x); b.next.append(None); b.dirty = True
    return k, q


def build(o, D, n0, log=print):
    """(盤面 Board（宇宙船は入っていない）, 塊の一覧, 始まりの時刻, 銃の場所, 衝突の場所)"""
    F = []; b, T0, G, ev = start(o, D, dict(zip(sorted(D["regs"]), n0)), log, ships=F); w = lambda c: whole(b, c); rows = [np.c_[b.id, b.pos]]; by = {}
    for n, s in F:
        by.setdefault(n, []).append(s)
    for n, s in by.items():
        x = ship_rows(w, D, T0, n, s); rows.append(x)
        for j in (0, -1):                                                   # はしの 2 隻を、セルどうしで比べる
            assert set(map(tuple, (b.shape[x[j, 0]] + x[j, 1:]).tolist())) == set(map(tuple, at(D["L"][n], s[j], T0).tolist()))
    b.table(); return b, np.concatenate(rows), T0, G, ev


def ship_at(E, i, p, near):
    """宇宙船（形 i、位置 p）がいるか：1 = いる、0 = いない、-1 = どちらでもない（logic36_compare.py と同じ決め方）。
    ふつうは塊の表を引く。近くに銃や衝突がある所（near）では、ほかの塊とくっついていることがあるので、セルを 1 つずつ見る"""
    h = E.has(i, p)
    if h or not near:
        return h
    q = np.array(p); x = E.rows((q - 80, q + 80)); has = set(map(tuple, np.concatenate([E.b.shape[y[0]].astype(np.int64) + y[1:] for y in x]).tolist())) if len(x) else set(); c = [tuple(v) in has for v in (E.b.shape[i].astype(np.int64) + q).tolist()]; return 1 if all(c) else 0 if sum(c) < len(c) / 2 else -1


def agree(E, D, n0, F, T, G, ev):
    """logic36_compare.py と同じ照合：論理の計算が予想する宇宙船の有無と、盤面を 1 隻ずつ比べる。(食い違い, 比べた数)"""
    ix, S, al = simulate(D, n0, F, T); bad, k = [], 0; w = lambda c: whole(E.b, c)
    for n, l in D["L"].items():
        if n[0] in "LK" and "." in n or not ev[n]:
            continue
        pos = (T - l[1] - GP * S) / P; lo = G[n] + 4 if n != "START" else -10**9; m = (pos > lo) & (pos < max(ev[n]) + 4) & ~((n[:2] == "T.") & (pos > HIT[0] - 1e-6) & (pos < HIT[1]))
        for e in ev[n]:
            m &= np.abs(pos - e - 1) >= 3.5
        j = np.flatnonzero(m)
        if len(j):
            for q, (i, *p) in zip(j.tolist(), ship_rows(w, D, T, n, S[j]).tolist()):
                k += 1
                want = int(al[ix[n], q]); v = ship_at(E, i, p, (n in G and pos[q] < G[n] + 20) or min(abs(pos[q] - e) for e in ev[n]) < 12)
                if v != want and (v if v else ship_at(E, i, p, True)) != want:
                    bad.append((n, int(S[q]), round(float(pos[q]), 1), int(al[ix[n], q])))
    return bad, k


def signal(E, D, n0, F, T):
    """止まった合図：止まる命令の列 Z の、最後の衝突の先（4〜40 目盛り）の枠に宇宙船がいるか。{列: (見た枠, いる数, 論理の予想と同じか)}"""
    ix, S, al = simulate(D, n0, F, T); out = {}; w = lambda c: whole(E.b, c)
    for j, i in enumerate(D["prog"]):
        if i[0] == "dec" and i[2] == "H":
            n = f"Z{j}"; l = D["L"][n]; k = max(x[3] for x in D["kill"] if x[2] == n); s = np.arange(*sorted((int((T - l[1] - P * (k + 40)) // GP) + 1, int((T - l[1] - P * (k + 4)) // GP) + 1))); h = [E.has(i, p) for i, *p in ship_rows(w, D, T, n, s).tolist()]; pred = {int(a): bool(v) for a, v in zip(S, al[ix[n]])}; out[n] = (len(s), sum(h), all(pred[a] == bool(v) for a, v in zip(s.tolist(), h) if a in pred))
    return out


def audit(E, rng, k=6, r=420, steps=60):
    """変化のあった場所を k か所選び、そのまわり（±r マス）を、いまの盤面から logic36_cluster.py の Board でも steps 歩進め、影響の届かない内側（±(r - 4 × 歩数)）の全部のセルを比べる。計算は steps 歩進む。(比べた回数, 比べたセルの数)"""
    c = [E.at[x] for _, x in E.recent]; c = [np.array(E.pos(*a)[1] if isinstance(a[0], Line) else a[1]) for a in c]; c = [c[i] for i in rng.choice(len(c), min(k, len(c)), replace=False)]; cells = lambda q, w: np.concatenate([np.zeros((0, 3), np.int64)] + [E.b.shape[y[0]].astype(np.int64) + y[1:] - q for y in E.rows((q - w - 60, q + w + 60))]); W = []; n = 0
    for q in c:
        b = Board(); b.add(cells(q, r)); W.append(b)
    for t in range(1, steps + 1):
        E.run(E.done + 1)
        for q, b in zip(c, W):
            b.step(); w = r - 4 * t; u, v = (x[(np.abs(x) < w).all(1)] for x in (b.cells(), cells(q, w)))
            if t % 5 == 0:
                assert len(u) == len(v) and (u[np.lexsort(u.T)] == v[np.lexsort(v.T)]).all(), f"Board と違う：歩 {E.done} 場所 {q}"
                n += len(u)
    return len(c) * (steps // 5), n


if __name__ == "__main__":
    o, path, n0, F, out = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3].split(",")], int(sys.argv[4]), sys.argv[5]; R.init(o); D = settle(read_layout(path)); t0 = time.time(); FR = D["N"] * GP; every = int(sys.argv[6]) if len(sys.argv) > 6 else FR // 4 // 400 * 400; mem = lambda: round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2); sec = lambda: round(time.time() - t0)
    end, log = simulate(D, n0, F); print("論理の計算：終わりの数", end, "1 コマ", FR, "世代", sec(), "秒", flush=True); b, x, T0, G, ev = build(o, D, n0); pop = int(b.cnt[x[:, 0]].sum()); print("はじめのセル", pop, "塊", len(x), sec(), "秒", mem(), "GB", flush=True)
    E = Events(x, b); B = np.array(module(o)[0].D["block"], np.int64); N = Count(E, D, B); E.run(0); print("線", len(E.lines), "点", len(E.cur), sec(), "秒", mem(), "GB", flush=True); bad, k = agree(E, D, n0, F, T0, G, ev); assert not bad, bad[:5]; h0 = signal(E, D, n0, F, T0); print("はじめの形の照合 ★ 一致", k, "隻 合図", h0, flush=True); g = 0; tot = 0; first = None; nh = 0; rng = np.random.default_rng(1); au = [0, 0]
    while g < FR * F:
        if g % FR == 0:                                                     # 1 コマに 1 回
            au = [x + y for x, y in zip(au, audit(E, rng))]
        g += every; N.run(g // b.n)
        for a, c in N.hist[nh:]:
            print("★ 数", c, "世代", a, "コマ", round(a / FR, 2), sec(), "秒", flush=True)
        nh = len(N.hist)                                                  # 論理の計算は、いまのコマの少し先まででよい（この時刻に飛んでいる枠は、全部入る）
        f = min(F, g // FR + 6); bad, k = agree(E, D, n0, f, T0 + g, G, ev); tot += k
        if bad:
            raise RuntimeError(f"世代 {g}：論理の予想と違う {len(bad)} 件 {bad[:5]}")
        h = signal(E, D, n0, f, T0 + g); lit = any(v[1] for v in h.values()); assert all(v[2] for v in h.values()), h; print("照合", tot, "隻 ★ 一致 世代", g, "コマ", round(g / FR, 2), "変化", E.work, "組", E.evals, "線", len(E.lines), "点", len(E.cur), "合図", h if lit else "なし", "Board との比べ", au, sec(), "秒", mem(), "GB", flush=True)
        if lit and first is None:
            first = dict(gen=g, lines=h); stop = g + halt_wait(D)             # 合図のあと、始まった ±1 が済むまで待って、答えを読む
        json.dump(dict(layout=path, start=n0, T0=T0, gens=g, start_cells=pop, chunks=len(x), counts=N.hist, logic=end, compared=tot, mismatches=0, local_board_checks=au[0], local_board_cells=au[1], halt=first, halt_at_start=h0, changes=E.work, groups=E.evals, seconds=sec(), program="logic36_u22.py + logic36_events.py"), open(out, "w"))
        if first and g >= stop:
            print("止まった。答え", N.prev, "論理の計算", end, "★ 一致" if N.prev == end else "違う", flush=True); break
