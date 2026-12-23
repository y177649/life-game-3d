"""3,6/5：はじめの形（logic36_events_run.py が取っておいた .pkl）から、全部の塊を毎歩計算する版（logic36_cluster.py の Board）と、
出来事の順の版（logic36_events.py）を、盤面の全部のセルで比べる。U22 のような大きい機械で、はじめの短い区間を直に確かめるためのもの。
usage: python -X utf8 logic36_events_board.py はじめの形.pkl 歩数（1 歩 = 4 世代）"""
import hashlib
import pickle
import sys
import time

import numpy as np

from logic36_cluster import Board
from logic36_events import Events


def fine(c, y):
    """塊の一覧を、つながった塊まで分けた一覧 (形のハッシュ, 位置) と、ハッシュから形を引く表"""
    out, T = [], {}; c.table()
    for i in np.unique(y[:, 0]).tolist():
        q = y[y[:, 0] == i, 1:]
        for j, *p in c.split(c.shape[i].astype(np.int64)):
            s = c.shape[j].astype(np.int64); k = int(np.frombuffer(hashlib.sha256(s[np.lexsort(s.T[::-1])].tobytes()).digest()[:8], np.int64)[0]); T[k] = s; out.append(np.c_[np.full(len(q), k), q + p])
    return np.concatenate(out), T


def differ(u, v):
    """両方にある塊を除いて、残りをセルに直して比べる：(残りの塊の数, 残りのセルの数, 食い違うセルの数)"""
    (a, S), (b, T) = u, v; T = S | T; k = np.dtype([("", np.int64)] * 4); w = lambda x: np.ascontiguousarray(x).view(k).ravel(); p, q = w(a), w(b); assert len(np.unique(p)) == len(p) and len(np.unique(q)) == len(q)
    f = lambda x: np.concatenate([np.zeros((0, 3), np.int64)] + [T[int(r[0])] + r[1:] for r in x]); p1, q1 = a[~np.isin(p, q)], b[~np.isin(q, p)]; c, d = [set(map(tuple, f(x).tolist())) for x in (p1, q1)]; assert len(c) == sum(len(T[int(r[0])]) for r in p1) and len(d) == sum(len(T[int(r[0])]) for r in q1)
    return (len(p1), len(q1)), (len(c), len(d)), len(c ^ d)


if __name__ == "__main__":
    b, x, T0, cells = pickle.load(open(sys.argv[1], "rb")); n = int(sys.argv[2]); t = time.time(); B = Board(); B.t = T0; B.shape = list(b.shape); B.ids = dict(b.ids); B.next = [None] * len(b.shape); B.id = x[:, 0].copy(); B.pos = x[:, 1:].copy(); B.table(); E = Events(x, b); print("はじめのセル", cells, "塊", len(x), "用意", round(time.time() - t, 1), "秒", flush=True)
    for s in range(1, n + 1):
        B.step()
        if s in (3, 12, 30, 75, 150, 300, 600, 1200, 2400) or s == n:
            E.run(s); B.table(); m = int(B.cnt[B.id].sum()); r = differ(fine(B, np.c_[B.id, B.pos]), fine(E.b, E.rows())); print("世代", s * 4, "セル", m, "分け方の違う塊", r[0], "そのセル", r[1], "★ 全部のセルが同じ" if r[2] == 0 else f"★★ 違うセル {r[2]}", round(time.time() - t, 1), "秒", flush=True); assert r[2] == 0
