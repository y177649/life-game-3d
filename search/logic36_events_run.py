"""3,6/5：カウンター機械の全体を、はじめの形から、出来事の順の計算（logic36_events.py、近似なし）で動かす。宇宙船は 1 隻も取り除かない。
はじめの形は logic36_whole.py の start と同じもの。ただし、全部のセルを並べずに、塊 (形の番号, 位置) の一覧で作る（U22 は約 5 億セルで、並べるとメモリに入らないため）。
  1 隻だけで離れている宇宙船は、形を 1 度だけ塊に分けて、位置をずらして使う。箱のすき間が 2n マス以内の部品どうしは、セルを合わせてから塊に分ける。
usage: python -X utf8 logic36_events_run.py DIR 置き方 same はじめの数,…                   start の作った形と、塊の一覧が同じかを確かめる（小さい機械だけ）
       python -X utf8 logic36_events_run.py DIR 置き方 run はじめの数,… コマの数 記録.json   動かす（コマの数は小数でもよい。1/4 コマごとに、論理の予想と比べる）。
                                                                                     続けてファイルの名前を書くと、はじめの形をそこに取っておいて、次から使う。その次の数 k で、照合を k/16 コマごとにする"""
import json
import pickle
import sys
import time

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

import logic36_module2 as M2
import logic36_r110 as R
from logic36 import GP, P
from logic36_circuit import V
from logic36_cluster import Board, pairs
from logic36_compile import module
from logic36_layout_proof import check, settle
from logic36_compare import HIT
from logic36_logic import read_layout, simulate
from logic36_whole import Quiet, at, counter_state, fresh, start


def start_rows(o, D, n0, log=print, lead=800):
    """(形の表を持つ Board, 塊の一覧, 始まりの時刻)。D は check に合格した配置"""
    bad = check(o, D)[0]; D = D if bad else settle(D); L, kill, N = D["L"], D["kill"], D["N"]; bad, s, G = (bad, None, None) if bad else check(o, D); log("間隔の検査", "★ 合格" if not bad else bad[:5], s, flush=True); assert not bad
    Q = Quiet(D); Q.check(); hit = min(L[b][1] + P * kb + GP * m for a, ka, b, kb, m in kill if a == "START"); T0 = int(hit) - lead; ev = {n: [] for n in L}; mid = {n: set() for n in L}; b = Board(); b.t = T0; C = []
    for a, ka, c, kb, m in kill:
        ev[a].append(ka); ev[c].append(kb)
    pre = lambda n, s: (T0 - L[n][1] - GP * s) / P; has = lambda n, s, k: 0 <= s < N if n == "START" else bool(Q.alive(n, k)[s % N]); MID, grp = [], []
    for a, ka, c, kb, m in kill:                                            # 衝突の途中にいる枠（start と同じ）
        for s in range(int((T0 - L[c][1] - P * kb - 3.3 * P) // GP) - 1, int((T0 - L[c][1] - P * kb + 1.6 * P) // GP) + 2):
            if -1.5 < pre(c, s) - kb < 3.3:
                mid[a].add(s - m); mid[c].add(s); MID.append({(a, s - m): ka, (c, s): kb})
    for d in MID:
        near = [g for g in grp if g.keys() & d.keys()]; grp = [g for g in grp if not (g.keys() & d.keys())]; d = dict(d)
        for g in near:
            d = {x: min(d.get(x, 10**9), g.get(x, 10**9)) for x in d.keys() | g.keys()}
        grp.append(d)
    for d in grp:
        w = [at(L[n], x, T0 - 300) for (n, x), k in d.items() if has(n, x, k)]
        if w:
            x = Board(); x.add(np.concatenate(w)); [x.step() for _ in range(300 // x.n)]; C.append(x.cells())
    e = len(C); C = [c for c in C if len(c)]; log("衝突の途中", e, "もう全部消えたもの", e - len(C), flush=True)
    for r, (q, t) in D["base"].items():
        e, lim = counter_state(o, T0 - t, n0[r], log); C.append(e + np.array(q))
        for nm, s in lim.items():
            mid[f"{nm}.{r}"] |= {("<=", s)}
    F, SP, SS = [], [], []                                                  # 宇宙船の型（セル）、宇宙船ごとの (型, 位置)、大きさ
    for n, l in L.items():
        if n[0] in "LK" and "." in n:
            continue
        done = next((x[1] for x in mid[n] if isinstance(x, tuple)), None); s1 = N - 1; end = max(ev[n]) + 5 if done is None else 0
        if n != "START":
            d, t, q = l; c, s0 = R.place((d, int(t + P * G[n] - T0 + GP), np.asarray(q) + 15 * G[n] * V(*d)), 0); C.append(fresh(M2.run(c, GP, 10**6), l, s0, T0, s0 in mid[n])); assert len(C[-1]), n; s1 = s0 - 1
        s = np.arange(0 if n == "START" else int((T0 - l[1] - P * end) // GP), s1 + 1); k = pre(n, s); ok = (k < end) & ~np.isin(s, [x for x in mid[n] if not isinstance(x, tuple)])
        if done is not None:
            ok &= s > done
        if n == "START":
            ok &= (s >= 0) & (s < N)
        else:                                                               # 手前にある衝突の数が同じ宇宙船は、まとめて調べる
            e = np.sort([kb for kb, a, ka in Q.K.get(n, [])]); u = np.searchsorted(e, k, "left"); live = np.zeros(len(s), bool)
            for x in np.unique(u[ok]).tolist():
                w = u == x; live[w] = Q.alive(n, k[w].max())[s[w] % N]
            ok &= live
        s = s[ok]
        for m in range(5):                                                  # 5 枠（240 世代）で 180 マスずれて、同じ形になる
            w = s[s % 5 == m]
            if len(w):
                c = at(l, int(w[0]), T0); p = c.min(0); y = p - np.outer(w - w[0], 36 * np.array(V(*l[0]))); SP.append(np.c_[np.full(len(w), len(F)), y]); SS.append(np.tile(c.max(0) - p + 1, (len(w), 1))); F.append(c - p)
                assert np.array_equal(at(l, int(w[-1]), T0), F[-1] + y[-1])
    S = np.concatenate(SP).astype(np.int64); h = len(C); pos = np.concatenate([np.array([c.min(0) for c in C]), S[:, 1:]]).astype(np.int64); size = np.concatenate([np.array([np.ptp(c, 0) + 1 for c in C]), np.concatenate(SS)]).astype(np.int64)
    log("部品", h, "宇宙船", len(S), flush=True); pr = pairs(pos, size, 2 * b.n); k, lab = connected_components(coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(len(pos),) * 2), directed=False); cnt = np.bincount(lab); one = (cnt[lab] == 1)[h:]; rows = []; cells = 0
    for f in range(len(F)):                                                 # 離れている宇宙船
        w = S[one & (S[:, 0] == f), 1:] if len(F) < 200 else None
        if w is None:
            break
        for i, *p in b.split(F[f]):
            rows.append(np.c_[np.full(len(w), i), w + p])
        cells += len(w) * len(F[f])
    else:
        w = 0
    if w is None:                                                           # 型が多いとき：型の順に並べて切り分ける
        rows, cells = [], 0; T = S[one]; T = T[np.argsort(T[:, 0], kind="stable")]; u, a = np.unique(T[:, 0], return_index=True)
        for f, w in zip(u.tolist(), np.split(T[:, 1:], a[1:])):
            cells += len(w) * len(F[f])
            for i, *p in b.split(F[f]):
                rows.append(np.c_[np.full(len(w), i), w + p])
    m = np.flatnonzero(np.r_[np.ones(h, bool), ~one]); m = m[np.argsort(lab[m], kind="stable")]; g = np.split(m, np.flatnonzero(np.diff(lab[m])) + 1); log("合わせて分ける組", len(g), "いちばん大きい組", max(map(len, g)), flush=True)
    for w in g:
        u = np.concatenate([C[x] if x < h else F[S[x - h, 0]] + S[x - h, 1:] for x in w.tolist()]); assert len(np.unique(u, axis=0)) == len(u), "重なり"; rows.append(np.array(b.split(u), np.int64)); cells += len(u)
    b.table(); return b, np.concatenate(rows).astype(np.int64), T0, cells


def compare(E, D, n0, F, T0, G, only=None):
    """今の盤面の宇宙船を、論理の計算の予想と 1 隻ずつ比べる（比べる枠と、衝突の途中を除く決まりは logic36_compare.py と同じ）：(食い違い, 比べた数)。only：この列だけ"""
    T = T0 + E.done * E.n; ix, S, al = simulate(D, n0, F, T); ev = {n: [] for n in D["L"]}; bad, k = [], 0
    for a, ka, b, kb, m in D["kill"]:
        ev[a].append(ka); ev[b].append(kb)
    for n, l in D["L"].items():
        if n[0] in "LK" and "." in n or not ev[n] or only and n not in only:
            continue
        pos = (T - l[1] - GP * S) / P; e = np.array(ev[n]); u = (pos > (G[n] + 4 if n != "START" else -10**9)) & (pos < e.max() + (40 if only else 4)) & (np.abs(pos[:, None] - e - 1).min(1) >= 3.5)
        if only:
            u &= pos > e.max() + 4                                          # 最後の衝突の先
        if n[:2] == "T.":
            u &= ~((pos > HIT[0] - 1e-6) & (pos < HIT[1]))
        f = {}
        for j in np.flatnonzero(u).tolist():
            s = int(S[j]); m = s % 5
            if m not in f:                                                  # 5 枠で 180 マスずれて、同じ形になる
                i, q = E.whole(at(l, s, T)); assert E.orbit(i) is not None, "宇宙船の形でない"; f[m] = s, i, q
            s0, i, q = f[m]; v = E.has(i, q - (s - s0) * 36 * np.array(V(*l[0]))); k += 1
            if v != int(al[ix[n], j]):
                bad.append((n, s, round(float(pos[j]), 1), int(al[ix[n], j]), v))
    return bad, k


def halts(D):
    """止まる命令へ進む列"""
    out = []
    for j, x in enumerate(D["prog"]):
        t = {"S": x[2]} if x[0] in ("inc", "+") else {"Z": x[2], "V": x[3]}
        out += [f"{c}{j}" for c, y in t.items() if not isinstance(y, int) or not 0 <= y < len(D["prog"])]
    return out


def signal(E, D, l, T0):
    """列 l の、最後の衝突の先 4〜40 の場所にある全部の枠と、そのうち宇宙船がいる数"""
    T = T0 + E.done * E.n; k = max(a[3] for a in D["kill"] if a[2] == l); k = max([k] + [a[1] for a in D["kill"] if a[0] == l]); L = D["L"][l]; s = [q for q in range(int((T - L[1] - P * (k + 40)) // GP), int((T - L[1] - P * (k + 4)) // GP) + 2) if k + 4 < (T - L[1] - GP * q) / P < k + 40]; n = 0
    for q in s:
        i, p = E.whole(at(L, q, T)); n += E.orbit(i) is not None and E.has(i, p)
    return len(s), int(n)


if __name__ == "__main__":
    from logic36_events import Events
    from logic36_events_check import Count
    from logic36_u22 import audit
    o, path, what, n = sys.argv[1:5]; n0 = [int(x) for x in n.split(",")]; R.init(o); D = settle(read_layout(path)); t = time.time(); sv = sys.argv[7] if len(sys.argv) > 7 else None
    try:
        b, x, T0, cells = pickle.load(open(sv, "rb"))
    except (TypeError, FileNotFoundError):
        b, x, T0, cells = start_rows(o, D, n0)
        if sv:
            pickle.dump((b, x, T0, cells), open(sv, "wb"), 4)
    print("はじめの形", round(time.time() - t, 1), "秒 セル", cells, "塊", len(x), "T0", T0, flush=True)
    if what == "same":
        c, T1, _, _ = start(o, D, n0, log=lambda *a, **k: None); y = lambda b, i, p: sorted((b.shape[j].astype(np.int16).tobytes(), *q) for j, q in zip(i.tolist(), p.tolist())); u, v = y(b, x[:, 0], x[:, 1:]), y(c, c.id, c.pos); print("塊", len(u), len(v), "★ 同じ" if T0 == T1 and u == v else ("違う", len(set(u) ^ set(v))))
        raise SystemExit
    out = sys.argv[6]; t = time.time(); E = Events(x, b); N = Count(E, D, np.array(module(o)[0].D["block"], np.int64)); F = D["N"] * GP; del x; print("用意", round(time.time() - t, 1), "秒 線", len(E.lines), "点", len(E.cur), flush=True); t = time.time(); end = int(float(sys.argv[5]) * F - T0) // E.n; q = F // 16 // E.n; ev = int(sys.argv[8]) if len(sys.argv) > 8 else 4; G = check(o, D)[2]; H = halts(D); tot, seen, i, au, rng = 0, [], 0, [0, 0], np.random.default_rng(1); print("止まる列", H, "はじめ", [signal(E, D, h, T0) for h in H] if E.done >= 0 else "", flush=True)
    while E.done < end:
        if i % 8 == 0:                                                      # 半コマごとに、変化のあった 6 か所のまわりを、全部の塊を進める計算（Board）でも 240 世代進めて、全部のセルを比べる
            au = [x + y for x, y in zip(au, audit(E, rng))]
        N.run(min(end, (max(E.done, 0) // q + 1) * q)); g = E.done * E.n; h = {x: signal(E, D, x, T0) for x in H}; i += 1
        if any(v[1] for v in h.values()) and not seen:
            seen = [g, h]; print("★ 止まった合図", seen, flush=True)
        if i % ev == 0 or E.done >= end or seen and seen[0] == g:
            t1 = time.time(); bad, k = compare(E, D, n0, int((g + T0) // F) + 3, T0, G); tot += k; t += time.time() - t1; print("Board との比べ", au, "照合", k, "隻 不一致", len(bad), bad[:5], round(time.time() - t1, 1), "秒", flush=True); assert not bad
        print("世代", g, "コマ", round((g + T0) / F, 3), "計算", round(time.time() - t, 1), "秒 変化", E.work, "新しい組", E.evals, "点", len(E.cur), "線", len(E.lines), "数", N.hist[-1:], flush=True)
        json.dump(dict(layout=path, start=n0, T0=T0, start_cells=cells, gens=g, frame=round((g + T0) / F, 4), counts=N.hist, compared=tot, mismatches=0, local_board_checks=au[0], local_board_cells=au[1], halt=seen, changes=E.work, seconds=round(time.time() - t, 1), program="logic36_events.py"), open(out, "w"))
