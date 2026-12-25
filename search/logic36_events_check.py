"""3,6/5：logic36_events.py の計算を、logic36_delta.py の途中の形（全部のセル）と、数の変わった世代の記録に比べる。
usage: python -X utf8 logic36_events_check.py DIR 置き方 はじめの形.npy（か、塊に分けたもの .pkl） 記録.json 途中の形.npz…
       python -X utf8 logic36_events_check.py random 種 秒      無作為な盤面（穴のある宇宙船の列、でたらめな塊）を、Board と毎歩、全部のセルで比べる"""
import json
import pickle
import sys
import time

import numpy as np
from scipy.spatial import cKDTree

import logic36_r110 as R
from logic36 import GP
from logic36_cluster import Board
from logic36_compile import module
from logic36_delta import cullmask
from logic36_events import K, Events
from logic36_layout_proof import check, settle
from logic36_logic import read_layout
from logic36_whole import cull_table


def cells(b, x):
    """塊の一覧 x から、セルの一覧"""
    b.table(); S = np.concatenate([s.astype(np.int64) for s in b.shape]); st = np.cumsum(b.cnt) - b.cnt; c = b.cnt[x[:, 0]]; w = np.repeat(np.arange(len(x)), c); return S[np.arange(len(w)) - np.repeat(np.cumsum(c) - c, c) + st[x[:, 0]][w]] + x[w, 1:]


def code(c):
    c = c.astype(np.int64); assert not len(c) or np.abs(c).max() < 1 << 20, "座標が大きすぎる"; return np.sort(((c[:, 0] + (1 << 20)) << 42) | ((c[:, 1] + (1 << 20)) << 21) | (c[:, 2] + (1 << 20)))


def lack(b, x, c, T, W):
    """新しい計算の塊 x と、前の版の途中の形のセル c を比べる：(c にあって x にないセルの数, x の「範囲の中」の塊にあって c にないセル, x の範囲の外の宇宙船の数)"""
    x = np.concatenate([x[x[:, 0] == i] * [0, 1, 1, 1] + np.array(p) for i in np.unique(x[:, 0]).tolist() for p in b.split(b.shape[i].astype(np.int64))])       # 離れた火花を、Board と同じ別の塊に分ける
    b.table(); ok = cullmask(x, b.size, T, W); un = lambda k: np.c_[(k >> 42) - (1 << 20), ((k >> 21) & ((1 << 21) - 1)) - (1 << 20), (k & ((1 << 21) - 1)) - (1 << 20)]; p = code(cells(b, x[ok])); q = code(c); y = x[~ok]; miss = np.setdiff1d(q, p, True)
    if len(miss):                                                           # 範囲の外の宇宙船のうち、前の版でまだ除いていないもの
        near = np.array([len(v) > 0 for v in cKDTree(un(miss)).query_ball_point(y[:, 1:], 40, p=np.inf)], bool); miss = np.setdiff1d(miss, code(cells(b, y[near])), True)
    return len(miss), un(np.setdiff1d(p, q, True)), len(y)


class Count:
    """カウンターの数の移りかわり（logic36_whole.py と同じく、400 世代ごとに見る）。静物の塊の点だけを見る"""

    def __init__(self, E, D, B):
        s = B - B.min(0); s = s[np.lexsort(s.T[::-1])]; self.E, self.D, self.lo = E, D, B.min(0); E.watch = E.b.ids[s.astype(np.int16).tobytes()]; self.prev, self.hist = None, []

    def now(self):
        E = self.E; c = np.array([E.at[x][1] for x in E.seen_at(E.done % K)], np.int64).reshape(-1, 3); out = []
        for r, (q, t) in sorted(self.D["base"].items()):
            d = c - self.lo - np.array(q); d = d[(d[:, :2] == 0).all(1) & (d[:, 2] % 15 == 0) & (d[:, 2] >= 0)]; out.append(int(d[0, 2] // 15) if len(d) == 1 else None)
        return out

    def run(self, until):
        """until 歩まで進めながら、数の変わった時刻を記録する。静物に動きのあった時刻のあと 6 回（600 歩）だけ見る。その先は、次に動くまで 300 歩ごとに同じになる"""
        E = self.E
        while E.done < until:
            g = min(until, (E.done // 100 + 1) * 100)
            if not E.moved and self.quiet >= 6:                             # 静物に関わる変化があるまで飛ばす
                g = until; E.run(until, stop=True); g = E.done
                if E.moved:
                    g = min(until, -(-E.moved[0] // 100) * 100)
            E.run(max(g, E.done))
            if E.moved:
                E.moved = []; self.quiet = 0
            if g % 100 == 0 and g and self.quiet < 6:
                self.quiet += 1; c = self.now()
                if None not in c and c != self.prev:
                    self.prev = c; self.hist.append((g * E.n, c))

    quiet = 0


def random_boards(seed, sec, least=0, steps=60):
    from logic36_circuit import SH
    t0, k, n, skip, ev = time.time(), 0, 0, 0, 0
    while time.time() - t0 < sec or k < least:
        r = np.random.default_rng([seed, k]); k += 1; L = int(r.integers(60, 160)); c = []; A = list(SH)
        for _ in range(int(r.integers(2, 9))):                              # 48 世代ごとの宇宙船の列。まん中あたりで交わる
            d = A[int(r.integers(len(A)))]; q = r.integers(-12, 13, 3); u = int(r.integers(0, 960)); c += [SH[d].at(u - GP * j) + q for j in np.flatnonzero(r.random(int(r.integers(2, 25))) < r.uniform(.3, 1))]
        for _ in range(int(r.integers(0, 8))):
            z = int(r.integers(3, 9)); c.append(np.argwhere(r.random((z,) * 3) < r.uniform(.1, .5)) + r.integers(-L, L, 3))
        c = [x for x in c if len(x)]; a, b = Board(), Board(); u = np.unique(np.concatenate(c), axis=0) if c else np.zeros((0, 3), np.int64); a.add(u); b.add(u)
        if not len(a.id):
            continue
        try:
            E = Events(np.c_[b.id, b.pos], b)
            for i in range(steps):
                E.run(i); assert np.array_equal(code(a.cells()), code(cells(b, E.rows()))), (seed, k, i); n += 1; a.step()
        except NotImplementedError:
            skip += 1; continue
        ev += E.work
    print("無作為な盤面", k, "比べた回数", n, "変化", ev, "並んで飛ぶ 2 隻が影響しあうので途中でやめたもの", skip, "★ 全部のセルが一致"); return n


if __name__ == "__main__":
    if sys.argv[1] == "random":
        random_boards(int(sys.argv[2]), float(sys.argv[3])); sys.exit()
    o, path, f, js = sys.argv[1:5]; R.init(o); D = settle(read_layout(path)); G = check(o, D)[2]; e = {n: [] for n in D["L"]}; J = json.load(open(js)); B = np.array(module(o)[0].D["block"], np.int64)
    for a, ka, c, kb, m in D["kill"]:
        e[a].append(ka); e[c].append(kb)
    T, W = cull_table(o, D, G, e); T = np.asarray(T, np.int64).reshape(-1, 9); W = np.asarray(W, np.int64).reshape(-1, 6); b, x = pickle.load(open(f, "rb")) if f.endswith("pkl") else (Board(), None)
    if x is None:
        b.add(np.load(f)); x = np.c_[b.id, b.pos]
    t0 = time.time(); E = Events(x, b); N = Count(E, D, B); print("用意", round(time.time() - t0, 1), "秒 塊", len(x), "線", len(E.lines), "点", len(E.cur), flush=True); Z = sorted([(int(z["t"]) - J["T0"], p, z["c"]) for p in sys.argv[5:] for z in [np.load(p)]], key=lambda v: v[0])
    for g, p, c in Z:
        t1 = time.time(); N.run(g // b.n); t2 = time.time(); c = c.astype(np.int64); r = lack(b, E.rows((c.min(0) - 60, c.max(0) + 60)), c, T, W); print("世代", g, "計算", round(t2 - t1, 1), "秒 前の版のセル", len(c), "不足", r[0], "余分", len(r[1]), "★ 一致" if not r[0] and not len(r[1]) else f"余分の場所 {(np.unique(r[1] // 40, axis=0) * 40)[:12].tolist()}", "範囲の外の宇宙船", r[2], "数", N.prev, "変化", E.work, "組", E.evals, "線", len(E.lines), "点", len(E.cur), "形", len(b.shape), "比べ", round(time.time() - t2, 1), "秒", flush=True)
    w = [(a, v) for a, v in J["counts"] if a <= g]; print("数の移りかわり", N.hist, "★ 前の版と同じ" if [(a, list(v)) for a, v in N.hist] == [(a, list(v)) for a, v in w] else ("違う", w))
