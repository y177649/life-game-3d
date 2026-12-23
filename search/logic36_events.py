"""3,6/5：広い盤面を、変化のあった所だけ、出来事の順に計算する（近似なし）。配線の表は使わず、セルの位置関係だけから決める。
単位：1 歩 = 4 世代（logic36_cluster.py の Board と同じ）、1 周 = 12 歩 = 48 世代。セルは Board と同じ塊に分け、塊や近い組の 4 世代後は Board の計算を使う。
場所：(時刻を 12 で割った余り, 塊の形, 位置) を「場所」とよぶ。場所ごとに、塊がいるかどうかは、周ごとに変わる 0/1。変わらない場所は計算しない（logic36_delta.py と同じ考え方）。
線：1 つだけで飛ぶ宇宙船が通る場所を、順に j = lo, lo+1, … と並べたもの。ずっと先まで続くとみなす。
点：ほかの線や塊の場所と近く（すき間 2n マス以内）なりうる場所と、線でない塊の場所。どちらかに今いるかどうかによらず、通りうるものは全部「近い」とみなすので、点でない場所にいる宇宙船は、必ず孤立している。
  孤立した宇宙船は、1 歩で線の次の場所へ動く（1 度計算して確かめてある）。だから、点から点までは、着く時刻が出発の時刻だけで決まり、途中を計算しなくてよい。
影響しない近さ：2 つの塊が 1 つずつ動くとき、4 世代の途中のどの世代でも、両方のまわり（隣のマス）に入るマスが 1 つもないなら、近くても影響しない。どの組も影響しない塊の集まりは、1 つずつ動かしてよい。
  まとめて計算する組：影響しうる相手が今いる点（「熱い点」）から、近い点を全部たどる。熱くない点からは、熱い点だけをたどる。
  正しさ：4 世代後のマス p は、p から 4 マス以内のセルだけで決まる。p の 4 マス以内に来る塊は、互いに近い（すき間 2n マス以内）。その中に熱い点があれば、全部が同じ組に入る。なければ、どの 2 つも影響しあわないので、1 つずつ計算したものを合わせればよい。
  同じ向きに並んで飛ぶ 2 本の線は、どこまでも近い。この組は、ほかとの関係で点になった場所（prim）だけ、相手も点にする。影響しうる組は、同時にいないことを、宇宙船が点から出るたびに確かめる（同じ速さなので、次の点まで変わらない）。同時にいたら、計算をやめる。
計算：点の 0/1 が変わったら、変わる前（1 周前）と変わったあとの、近い点の組をそれぞれ計算し、出てくる塊の差を次の歩の変化にする。新しい場所が出てきたら、近いものを探して点を足す。
宇宙船は取り除かない（撃ちっぱなしの宇宙船は、いつまでも飛んでいく）。
比べる：logic36_events_check.py"""
import bisect
import heapq
from collections import deque

import numba as nb
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from logic36_cluster import Board
from logic36_module import run

K, FAR = 12, 10**15


class Gone:
    """prune で捨てた記録の印。値を見ようとしたら、必ず止まる（黙って 0 や 1 とみなさない）"""

    def stop(self, *_):
        raise LookupError("捨てた記録が必要になった（prune の far を大きくしてやり直す）")
    __bool__ = __int__ = __index__ = __eq__ = __ne__ = stop
    __hash__ = None

    def __reduce__(self):
        return "GONE"


GONE = Gone()


@nb.njit(cache=True)
def within(a, c, d, r):
    """セル a と、d だけずらしたセル c の、いちばん近い距離（座標の差の最大）が r 以下か"""
    for i in range(len(a)):
        x, y, z = a[i, 0] - d[0], a[i, 1] - d[1], a[i, 2] - d[2]
        for j in range(len(c)):
            if abs(c[j, 0] - x) <= r and abs(c[j, 1] - y) <= r and abs(c[j, 2] - z) <= r:
                return True
    return False


@nb.njit(cache=True)
def inside(c, z):
    """セル c の中に、セル z を平行移動した形がある所の全部（ずれ）"""
    m = c.max() + 1; g = np.zeros((m, m, m), np.bool_); out = []
    for x in c:
        g[x[0], x[1], x[2]] = True
    for i in range(len(c)):
        a, b, d = c[i, 0] - z[0, 0], c[i, 1] - z[0, 1], c[i, 2] - z[0, 2]; ok = True
        for j in range(len(z)):
            x, y, u = z[j, 0] + a, z[j, 1] + b, z[j, 2] + d
            if x < 0 or y < 0 or u < 0 or x >= m or y >= m or u >= m or not g[x, y, u]:
                ok = False; break
        if ok:
            out.append((a, b, d))
    return out


@nb.njit(cache=True)
def boxes(LO, HI, n, lo, hi, w):
    """箱の一覧のうち、箱 [lo, hi) とのすき間が、どの軸でも w 以下のもの"""
    out = np.empty(n, np.int64); k = 0
    for i in range(n):
        if LO[i, 0] - hi[0] <= w and lo[0] - HI[i, 0] <= w and LO[i, 1] - hi[1] <= w and lo[1] - HI[i, 1] <= w and LO[i, 2] - hi[2] <= w and lo[2] - HI[i, 2] <= w:
            out[k] = i; k += 1
    return out[:k]


class Grow:
    """箱の一覧（増えていく配列）"""

    def __init__(self):
        self.lo = np.zeros((64, 3), np.int64); self.hi = np.zeros((64, 3), np.int64); self.n = 0; self.ref = []

    def add(self, lo, hi, ref):
        if self.n == len(self.lo):
            self.lo = np.concatenate([self.lo, self.lo]); self.hi = np.concatenate([self.hi, self.hi])
        self.lo[self.n] = lo; self.hi[self.n] = hi; self.n += 1; self.ref.append(ref)

    def close(self, lo, hi, w):
        return [self.ref[i] for i in boxes(self.lo, self.hi, self.n, lo, hi, w).tolist()]


class Line:
    """key = (軌道, 横の座標 2 つ, 進む向きの座標の余り, 時刻の余り)。seg[頭の j] = [頭に着いた時刻…], [0/1…]（変わった時だけ）。頭は、点の次の場所か lo"""
    __slots__ = ("i", "orb", "tr", "x0", "ph", "lo", "slow", "node", "seg", "ax", "par", "hard")


class Events:
    def __init__(self, rows, b):
        """rows：時刻 0 の塊 (形の番号, 位置)。b：形の表を持つ Board"""
        self.b, self.n, self.w = b, b.n, 2 * b.n; self.orbs, self.oid = [], {}; self.lines, self.lkey, self.keys, self.tube = [], {}, [], Grow(); self.free, self.fkey = [Grow() for _ in range(K)], {}
        # 点ごと：cur（いちばん近い過去の周の 0/1）、adj（近い点）、at（線なら (線, j)、線でなければ (形, 位置)）、ph（時刻の余り）
        self.cur, self.adj, self.at, self.ph, self.prim = [], [], [], [], []; self.t = -1; self.now = {}; self.check = []; self.first = set(); self.sz = []; self.recent = deque(maxlen=400); self.heap = []; self.out, self.near_, self.fine, self.film, self.main = {}, {}, {}, {}, {}; self.work = self.evals = 0; self.watch = None; self.moved = []
        self.begin(np.asarray(rows, np.int64))

    # ---- 形
    def raw(self, i):
        b = self.b
        if b.next[i] is None:
            b.next[i] = b.split(run(b.shape[i], self.n, 10**7))
        return b.next[i]

    def step1(self, i):
        """形 i が 1 つだけのときの、1 歩あと [(形, ずれ)]"""
        return self.refine(self.raw(i))

    def refine(self, y):
        """塊の一覧の中の、宇宙船とそれに影響しない残りがくっついた塊を、分ける（Board は、すき間 2n - 1 マス以内のセルを 1 つの塊にするため、並んで飛ぶ 2 隻などが 1 つの塊になる）"""
        out = []
        for i, *p in y:
            f = self.fine.get(i)
            if f is None:
                f = self.fine[i] = self.parts(i)
            out += [(k, p[0] + q[0], p[1] + q[1], p[2] + q[2]) for k, *q in f]
        out = dict.fromkeys(out)
        for x in [x for x in out if x[0] in self.main]:                     # 本体と火花に分かれた宇宙船を、1 つの形にまとめる
            for k, d, o in self.main[x[0]]:
                w = [(u, x[1] + q[0], x[2] + q[1], x[3] + q[2]) for u, *q in o]
                if all(u in out for u in w):
                    [out.pop(u) for u in w + [x]]; out[(k, x[1] + d[0], x[2] + d[1], x[3] + d[2])] = 0; break
        return list(out)

    def whole(self, c):
        """セル c（離れていてもよい）を 1 つの形として登録する：(形, 位置)"""
        q = c.min(0); x = c - q; x = x[np.lexsort(x.T[::-1])]; key = x.astype(np.int16).tobytes(); k = self.b.ids.get(key)
        if k is None:
            k = self.b.ids[key] = len(self.b.shape); self.b.shape.append(x); self.b.next.append(None); self.b.dirty = True
        return k, q.astype(np.int64)

    def parts(self, i):
        c = self.b.shape[i].astype(np.int64)
        if len(c) > 400 or self.orbit(i) is not None:                       # 大きい塊（銃など）は分けない
            return [(i, 0, 0, 0)]
        for s in list(self.oid):
            if self.oid[s] is None or len(self.b.shape[s]) >= len(c):
                continue
            z = self.b.shape[s].astype(np.int64)
            for q in inside(c, z):
                e = set(map(tuple, (z + q).tolist())); rest = np.array([x for x in c.tolist() if tuple(x) not in e], np.int64)
                if not self.mix(self.frames(z + q, self.n), self.frames(rest, self.n)):
                    return [(s, *q)] + self.refine(self.b.split(rest))
        return [(i, 0, 0, 0)]

    def size(self, i):
        while len(self.sz) <= i:
            self.sz.append(self.b.shape[len(self.sz)].max(0).astype(np.int64) + 1)
        return self.sz[i]

    def orbit(self, i):
        """形 i が宇宙船なら (軌道の番号, 何歩目)、そうでなければ None。i が、火花の欠けた宇宙船の本体なら None だが、宇宙船の形は登録する"""
        if i in self.oid:
            return self.oid[i]
        self.oid[i] = None; c = self.b.shape[i].astype(np.int64)
        if not 20 <= len(c) <= 300:
            return None
        ids, off = [], []
        for _ in range(11):                                                 # 欠けた火花は、1 周期たてば出そろう
            if not 0 < len(c) <= 400:
                return None
            k, q = self.whole(c); ids.append(k); off.append(q); c = run(c, self.n, 10**7).astype(np.int64)
        v = off[10] - off[5]
        if ids[5] != ids[10] or len(set(ids[5:10])) != 5 or np.count_nonzero(v) != 1 or abs(v).max() != 15:
            return None
        ids = ids[5:10]
        if self.oid.get(ids[0]) is None and any(self.double(self.b.shape[x].astype(np.int64)) for x in ids):
            return None
        if self.oid.get(ids[0]) is None:
            off = np.array(off[5:10]) - off[5]; a = int(np.flatnonzero(v)[0]); r = len(self.orbs); sz = np.array([self.size(x) for x in ids]); self.orbs.append(dict(ids=ids, off=off, size=sz, a=a, s=int(np.sign(v[a])), tr=[x for x in range(3) if x != a], lo=off.min(0), hi=(off + sz).max(0)))
            for m, x in enumerate(ids):
                self.oid[x] = (r, m); self.fine[x] = [(x, 0, 0, 0)]; y = sorted(self.b.split(self.b.shape[x].astype(np.int64)), key=lambda u: -len(self.b.shape[u[0]]))
                if len(y) > 1:
                    q = np.array(y[0][1:]); self.main.setdefault(y[0][0], []).append((x, tuple((-q).tolist()), [(u, *(np.array(w) - q).tolist()) for u, *w in y[1:]]))
        return self.oid[i]

    def double(self, c):
        """セル c が、影響しあわずに並んで飛ぶ 2 隻以上の宇宙船か。そうなら、それぞれを宇宙船として登録しておく"""
        d = np.abs(c[:, None] - c[None]).max(2)
        for g in range(2, 9):
            k, lab = connected_components(coo_matrix(d <= g), directed=False); q = [c[lab == u] for u in range(k)]
            if 1 < k <= 4 and min(map(len, q)) >= 20 and all(self.orbit(self.whole(u)[0]) is not None for u in q):
                F = [self.frames(u, 20) for u in q]
                if not any(self.mix(F[u], F[v]) for u in range(k) for v in range(u)):
                    return True
        return False

    def frames(self, c, n):
        """セル c の 0〜n-1 世代後"""
        out = []
        for t in range(n):
            out.append(c); c = run(c, 1, 10**7).astype(np.int64).reshape(-1, 3) if len(c) else c
        return out

    def mix(self, A, C, d=(0, 0, 0)):
        """1 つずつ動く 2 つの形の、世代ごとのセル A と C（d だけずらす）。どれかの世代に、両方の隣に入るマスがあるか"""
        return any(within(a, c, d, 2) for a, c in zip(A, C))

    def shot(self, i):
        f = self.film.get(i)
        if f is None:
            f = self.film[i] = self.frames(self.b.shape[i].astype(np.int64), self.n)
        return f

    def touch(self, i, p, j, q):
        """形 i（位置 p）と形 j（位置 q）：0 = 遠い（Board.near の条件：セルどうしのすき間が 2n マスより大きい）、1 = 近いが影響しない、2 = 影響しうる"""
        d = (q[0] - p[0], q[1] - p[1], q[2] - p[2]); k = (i, j) + d; v = self.near_.get(k)
        if v is None:
            a, c = self.shot(i), self.shot(j); v = self.near_[k] = 0 if not within(a[0], c[0], d, self.w + 1) else 1 + self.mix(a, c, d)
        return v

    # ---- 線
    def addr(self, i, p, ph):
        """宇宙船 (形, 位置, 時刻の余り) の、線と j。線がなければ作る"""
        r, m = self.oid[i]; o = self.orbs[r]; f = o["off"][m]; a = o["a"]; q = [int(p[x]) - int(f[x]) for x in range(3)]; u, x0 = divmod(q[a] * o["s"], 15); j = 5 * u + m; k = (r, q[o["tr"][0]], q[o["tr"][1]], x0, (ph - j) % K); l = self.lkey.get(k)
        if l is None:
            l = self.line(k, j)
        return l, j

    def pos(self, l, j):
        o = l.orb; u, m = divmod(j, 5); f = o["off"][m]; p = [0, 0, 0]; p[o["a"]] = o["s"] * (15 * u + l.x0) + int(f[o["a"]]); p[o["tr"][0]] = l.tr[0] + int(f[o["tr"][0]]); p[o["tr"][1]] = l.tr[1] + int(f[o["tr"][1]]); return o["ids"][m], tuple(p)

    def line(self, k, j):
        l = Line(); l.i = len(self.lines); l.orb = self.orbs[k[0]]; l.tr = k[1:3]; l.x0 = k[3]; l.ph = k[4]; l.lo = j; l.hard = set(); l.slow = []; l.node = {}; l.seg = {j: ([], [])}; l.ax = l.orb["a"]; l.par = {}; self.lkey[k] = l; self.keys.append(k); self.lines.append(l); lo, hi = self.tubebox(l); self.tube.add(lo, hi, l); self.connect(l, j, None); return l

    def tubebox(self, l):
        """線が通りうる所の箱（進む向きには、ずっと先まで）"""
        o = l.orb; lo, hi = np.zeros(3, np.int64), np.zeros(3, np.int64)
        for x, v in zip(o["tr"], l.tr):
            lo[x], hi[x] = v + o["lo"][x], v + o["hi"][x]
        a = o["a"]; c = o["s"] * (15 * (l.lo // 5) + l.x0)
        lo[a], hi[a] = (c - 30, FAR) if o["s"] > 0 else (-FAR, c + 30); return lo, hi

    def span(self, l, lo, hi):
        """線 l の宇宙船の箱が、軸の向きで [lo, hi) と w 以内になりうる j の範囲（広め）"""
        a, s = l.ax, l.orb["s"]; x, y = (lo, hi) if s > 0 else (-hi, -lo); return max(l.lo, 5 * ((int(x) - self.w - 45) // 15)), 5 * ((int(y) + self.w + 45) // 15) + 5

    def connect(self, l, a, e):
        """線 l の j ∈ [a, e)（e = None なら、ずっと先まで）と、ほかの全部との近い組を探して、点にする"""
        lo, hi = self.tubebox(l); lim = FAR if e is None else e
        for m in self.tube.close(lo, hi, self.w):
            if m is not l and l.ax == m.ax and l.orb["s"] == m.orb["s"]:
                self.side(l, m)
            elif m is not l:
                for j, k, v in self.cross(l, a, lim, m):
                    self.join(self.slow(l, j), self.slow(m, k), v)
        for g in self.free:
            for x in g.close(lo, hi, self.w):
                self.meet(l, x, a, lim)

    def meet(self, l, x, a=-FAR, e=FAR):
        """線 l の j ∈ [a, e) と、線でない点 x"""
        i, p = self.at[x]; z = self.size(i); u, v = self.span(l, p[l.ax], p[l.ax] + int(z[l.ax])); u = max(u, a); u += (self.ph[x] - l.ph - u) % K
        for j in range(u, min(v, e), K):
            v_ = self.touch(*self.pos(l, j), i, p)
            if v_:
                self.join(self.slow(l, j), x, v_)

    def cross(self, l, a, e, m):
        """線 l の j ∈ [a, e) と、線 m の、近い組 (j, k, 近さ)。同じ時刻の余りの場所どうしだけ"""
        L, H = self.tubebox(l); M, N = self.tubebox(m); out = []
        ju, jv = self.span(l, M[l.ax], N[l.ax]); ju, jv = max(ju, a), min(jv, e)
        if jv - ju > 50000:
            self.long = getattr(self, "long", 0) + 1
        for j in range(ju, jv):
            i, p = self.pos(l, j); z = self.size(i); u, v = self.span(m, p[m.ax], p[m.ax] + int(z[m.ax])); u += (l.ph + j - m.ph - u) % K
            for k in range(u, v, K):
                y, q = self.pos(m, k); s = self.size(y)
                if all(q[d] - p[d] - z[d] <= self.w and p[d] - q[d] - s[d] <= self.w for d in range(3)):
                    c = self.touch(i, p, y, q)
                    if c:
                        out.append((j, k, c))
        return out

    def side(self, l, m):
        """同じ向きに飛ぶ線 l と m：宇宙船どうしの位置の差はずっと変わらないので、近い組 (j, j + d) は 5 周（60 歩）ごとにくり返す。1 回だけ調べて覚える"""
        if m.i not in l.par:
            f, g = {}, {}
            for j in range(60):
                i, p = self.pos(l, j); s = l.orb["s"]; u = 5 * ((s * p[l.ax] - m.x0 - 90) // 15); u += (l.ph + j - m.ph - u) % K
                for k in range(u, u + 72, K):
                    v = self.touch(i, p, *self.pos(m, k))
                    if v:
                        f.setdefault(j, []).append((k - j, v)); g.setdefault(k % 60, []).append((j - k, v))
                        if v == 2:                                          # 60 歩のどこかで影響しうる組（alone で調べる）
                            l.hard.add((m.i, k - j)); m.hard.add((l.i, j - k))
            l.par[m.i], m.par[l.i] = f, g
        if l.par[m.i]:
            for x in (l, m):
                for j in list(x.node):
                    if self.prim[x.node[j]]:
                        self.pair(x, j)

    # ---- 点
    def new(self, at, ph, prim=1):
        x = len(self.cur); self.cur.append(0); self.adj.append([]); self.at.append(at); self.ph.append(ph); self.prim.append(prim); return x

    def join(self, x, y, v):
        """v = 2：影響しうる、1：影響しない（番号を ~ で持つ）"""
        y_, x_ = (y, x) if v == 2 else (~y, ~x)
        if y_ not in self.adj[x]:
            self.adj[x].append(y_); self.adj[y].append(x_)

    def pair(self, l, j):
        """並んで飛ぶ線：線 l の点 j の、近い相手も点にする"""
        for i, f in l.par.items():
            m = self.lines[i]
            for d, v in f.get(j % 60, ()):
                if j + d >= m.lo:
                    self.join(l.node[j], self.slow(m, j + d, False), v)

    def value(self, l, j, t, C={}):
        """線 l の場所 j に、時刻 t に宇宙船がいるか。点なら、C にある時刻 t の変化か、いちばん近い過去の周の値"""
        x = l.node.get(j)
        if x is not None:
            return C.get(x, self.cur[x])
        k = bisect.bisect_left(l.slow, j); a = l.lo if k == 0 else l.slow[k - 1] + 1; h, v = l.seg[a]; u = bisect.bisect_right(h, t - (j - a)); return v[u - 1] if u else 0

    def alone(self, l, j, t, C):
        """並んで飛ぶ線の、影響しうる相手が同時にいないこと。同じ速さで飛ぶので、点から出た所で確かめれば、次の点までずっと正しい"""
        for i, d in l.hard:
            m = self.lines[i]
            if j + d >= m.lo and self.value(m, j + d, t, C):
                raise NotImplementedError(f"時刻 {t}：影響しあう 2 隻が並んで飛んでいる（線 {l.i} と {i}）")

    def place(self, i, p, ph):
        """線でない塊の場所の点"""
        k = (ph, i, p); x = self.fkey.get(k)
        if x is None:
            x = self.fkey[k] = self.new((i, p), ph); lo = np.array(p); hi = lo + self.size(i); g = self.free[ph]
            for y in g.close(lo, hi, self.w):
                v = self.touch(i, p, *self.at[y])
                if v:
                    self.join(x, y, v)
            g.add(lo, hi, x)
            for l in self.tube.close(lo, hi, self.w):
                self.meet(l, x)
        return x

    def slow(self, l, j, prim=True):
        """線 l の場所 j を点にする。時刻 self.t までの計算は済んでいて、self.t + 1 の変化を集めているところ"""
        x = l.node.get(j)
        if x is not None:
            if prim and not self.prim[x]:
                self.prim[x] = 1; self.pair(l, j)
            return x
        x = l.node[j] = self.new((l, j), (l.ph + j) % K, prim); q = bisect.bisect_left(l.slow, j); a = l.lo if q == 0 else l.slow[q - 1] + 1; end = l.slow[q] if q < len(l.slow) else None; l.slow.insert(q, j); h, v = l.seg.pop(a); t = self.t; d = j - a
        if h:
            tl = t - (t - self.ph[x]) % K                                   # いちばん近い過去の周の時刻
            if tl >= 0:
                u = bisect.bisect_right(h, tl - d); self.cur[x] = v[u - 1] if u else 0
            else:                                                           # 計算を始める前：0 とみなし、はじめに着く宇宙船を必ず知らせる
                f = tl + K - d; u = bisect.bisect_right(h, f)
                if f <= t and u and v[u - 1] and h[u - 1] != f:           # f > t のものは、頭に着いた時に知らせる
                    h.insert(u, f); v.insert(u, 1)
        c = bisect.bisect_right(h, t - d)                                   # ここまでは、もう j を通った
        if d:
            l.seg[a] = (h, v)
            for u in range(c, len(h)):
                heapq.heappush(self.heap, (h[u] + d, l.i, j))
        else:
            for u in range(c, len(h)):
                self.now[x] = v[u]                                          # t + 1 に着くもの
        if j + 1 != end:
            l.seg[j + 1] = ([y + d + 1 for y in h[:c]], v[:c])
        elif c and h[c - 1] == t - d:
            self.now[l.node[end]] = v[c - 1]
        if (l.i, j) in self.first:
            self.now[x] = 1
        if 0 <= t < K and self.ph[x] == t and self.cur[x]:                  # はじめの 1 周：今の歩に j を通った宇宙船が、次の歩に j + 1 へ来ることを知らせる
            if j + 1 == end:
                self.now[l.node[end]] = 1
            else:
                self.first.add((l.i, j + 1))
        if prim:
            self.pair(l, j)
        return x

    # ---- はじめの形
    def begin(self, rows):
        G, near = {}, []; [self.orbit(i) for i in np.unique(rows[:, 0]).tolist()]; one = np.array([self.oid.get(i) is not None for i in range(rows[:, 0].max() + 1)]); u = one[rows[:, 0]]; rows = np.concatenate([rows[u], np.array(self.refine(rows[~u].tolist()), np.int64).reshape(-1, 4)])
        for i in np.unique(rows[:, 0]).tolist():                            # 宇宙船は、線ごとにまとめる
            r = self.orbit(i); P = rows[rows[:, 0] == i, 1:]
            if r is None:
                near += [(i, tuple(p)) for p in P.tolist()]; continue
            o = self.orbs[r[0]]; q = P - o["off"][r[1]]; u, x0 = np.divmod(q[:, o["a"]] * o["s"], 15); j = 5 * u + r[1]; k = np.c_[np.full(len(q), r[0]), q[:, o["tr"][0]], q[:, o["tr"][1]], x0, -j % K]; w = np.lexsort(np.c_[j, k].T); k, j = k[w], j[w]; h = np.r_[0, np.flatnonzero((k[1:] != k[:-1]).any(1)) + 1, len(k)].tolist()
            for c in range(len(h) - 1):
                G.setdefault(tuple(k[h[c]].tolist()), []).append(j[h[c]:h[c + 1]])
        G = {k: np.sort(np.concatenate(v)) for k, v in G.items()}; self.b.table()
        for k, j in G.items():
            self.line(k, int(j[0]))
        for i, p in near:
            self.now[self.place(i, p, 0)] = 1
        for k, J in G.items():
            l = self.lkey[k]; assert (np.diff(J) > 0).all(), "同じ宇宙船が 2 つある"
            for a in l.seg:
                q = bisect.bisect_left(l.slow, a); b = l.slow[q] if q < len(l.slow) else None; f = a + (-l.ph - a) % K; g = J[np.searchsorted(J, a):len(J) if b is None else np.searchsorted(J, b)]
                if not len(g):
                    continue
                n = (int(g[-1]) - f) // K + 1; on = np.zeros(n + 1, np.int8); on[(g - f) // K] = 1; on = on[::-1]      # 先にいるものほど、早く頭に着いた
                c = np.flatnonzero(np.diff(on)); h = [a - (f + K * (n - 1 - int(x))) for x in c]; v = on[c + 1].tolist(); l.seg[a] = (h, v)
                if b is not None:
                    for x in h:
                        heapq.heappush(self.heap, (x + b - a, l.i, b))
            if l.hard:
                for i, d in l.hard:
                    if len(np.intersect1d(J + d, G.get(self.keys[i], []))):
                        raise NotImplementedError("影響しあう 2 隻が、はじめから並んで飛んでいる")
            for j, x in l.node.items():
                if self.ph[x] == 0:
                    q = np.searchsorted(J, j)
                    if q < len(J) and J[q] == j:
                        self.now[x] = 1
        self.done = -1

    # ---- 計算
    def hot(self, x, val):
        """点 x に、影響しうる相手が今いるか"""
        for z in self.adj[x]:
            if z >= 0 and val(z):
                if not self.prim[x]:
                    raise NotImplementedError(f"時刻 {self.t + 1}：並んで飛ぶ 2 隻が影響しあう {[(self.at[y][0].i, self.at[y][1], self.prim[y], [w for w in self.adj[y]]) if isinstance(self.at[y][0], Line) else self.at[y] for y in (x, z)]}")
                return True
        return False

    def comp(self, x, val):
        """点 x と一緒に計算する点の組"""
        if not self.adj[x]:
            return [x]
        S, Q = {x}, [x]
        for y in Q:
            h = self.hot(y, val)
            for z in self.adj[y]:
                z = z if z >= 0 else ~z
                if z not in S and val(z) and (h or self.hot(z, val)):
                    S.add(z); Q.append(z)
        return Q

    def forward(self, q):
        """点の組（番号の順）から 1 歩あとに出る塊の行き先：(線の番号, j) か (-1, 点)"""
        r = self.out.get(q)
        if r is None:
            self.evals += 1; ph = (self.ph[q[0]] + 1) % K; it = [(self.pos(*self.at[x]) if isinstance(self.at[x][0], Line) else self.at[x]) for x in q]
            if len(q) == 1:
                i, p = it[0]; y = self.step1(i)
            else:
                it.sort(); p = it[0][1]; k = tuple((i, s[0] - p[0], s[1] - p[1], s[2] - p[2]) for i, s in it); y = self.b.group.get(k)
                if y is None:
                    u = np.concatenate([self.b.shape[c[0]] + np.array(c[1:]) for c in k]); assert len(np.unique(u, axis=0)) == len(u), "同時にいる塊が重なっている"; y = self.b.group[k] = self.refine(self.b.split(run(u, self.n, 10**7)))
            r = []
            for i, *d in y:
                s = (p[0] + d[0], p[1] + d[1], p[2] + d[2])
                if self.orbit(i) is None:
                    r.append((-1, self.place(i, s, ph)))
                else:
                    l, j = self.addr(i, s, ph); r.append((l.i, j))
            r = self.out[q] = tuple(r); assert len(set(r)) == len(r)
        return r

    def land(self, y, v):
        """行き先 y が、時刻 self.t + 1 に v になる"""
        i, j = y
        if i < 0:
            assert self.t < K or self.cur[j] != v, "行き先の値が、もうそうなっている"; self.now[j] = v; return
        l = self.lines[i]; x = l.node.get(j)
        if x is None:
            if j < l.lo:                                                    # 線が、もっと手前から始まっていた
                o = l.lo; self.slow(l, o); l.lo = j; l.seg[j] = ([], []); lo, hi = self.tubebox(l); self.tube.lo[i], self.tube.hi[i] = lo, hi; self.connect(l, j, o); return self.land(y, v)
            g = l.seg.get(j)
            if g is None:                                                   # 線の途中に、わきから入ってきた
                x = self.slow(l, j)
            else:
                h, w = g
                if (w[-1] if w else 0) != v or self.t < K:                 # はじめの 1 周は、前と同じ値でも必ず知らせる
                    h.append(self.t + 1); w.append(v); q = bisect.bisect_left(l.slow, j)
                    if q < len(l.slow):
                        heapq.heappush(self.heap, (self.t + 1 + l.slow[q] - j, i, l.slow[q]))
                else:
                    raise AssertionError("行き先の値が、もうそうなっている")
                return
        assert self.t < K or self.cur[x] != v, "行き先の値が、もうそうなっている"; self.now[x] = v

    def tick(self, t):
        """時刻 t の変化を全部計算し、時刻 t + 1 の変化を作る"""
        cur, C = self.cur, self.now; self.now = {}
        while self.heap and self.heap[0][0] == t:
            _, i, j = heapq.heappop(self.heap); l = self.lines[i]; q = bisect.bisect_left(l.slow, j); a = l.lo if q == 0 else l.slow[q - 1] + 1; g = l.seg.get(a)
            if a < j and g:                                                 # 線がそのあとで区切り直されていれば、当てはまるものがなく、何もしない
                h, v = g; u = bisect.bisect_left(h, t - (j - a))
                if u < len(h) and h[u] == t - (j - a):
                    C[l.node[j]] = v[u]
        if 0 < t <= K:                                                      # はじめの 1 周だけ：来なかった所を 0 にする
            for l in self.lines:
                for a, (h, v) in l.seg.items():
                    if (l.ph + a - t) % K == 0 and v and v[-1] and h[-1] < t and (l.i, a) not in self.first:
                        h.append(t); v.append(0); q = bisect.bisect_left(l.slow, a)
                        if q < len(l.slow):
                            heapq.heappush(self.heap, (t + l.slow[q] - a, l.i, l.slow[q]))
            if t == K:
                for x in range(len(cur)):                                   # 1 周前からいる点：線を流れてきたか、組の計算から出てきたのでなければ、もういない
                    if self.ph[x] == 0 and cur[x] and x not in C:
                        l, j = self.at[x]; C[x] = 0
                        if isinstance(l, Line) and j > l.lo and j - 1 not in l.node:
                            q = bisect.bisect_left(l.slow, j); a = l.lo if q == 0 else l.slow[q - 1] + 1; h, v = l.seg[a]; u = bisect.bisect_right(h, t - (j - a)); C[x] = v[u - 1] if u else 0
        for i, j in self.check:
            self.alone(self.lines[i], j, t, C)
        self.check = []; T = {x: v for x, v in C.items() if cur[x] != v}; self.t = t; self.first = set()
        if not T:
            return
        self.recent.append((t, next(iter(T)))); self.work += len(T); old = lambda z: cur[z]; new = lambda z: T.get(z, cur[z]); W = list(T); seen = set(W); so, sn = set(), set(); A, B = set(), set()
        for x in W:
            for val, s, out in ((old, so, A), (new, sn, B)):
                if x not in s and val(x):
                    q = self.comp(x, val); s.update(q)
                    for y in q:
                        if y not in seen:
                            seen.add(y); W.append(y)
                    out.add(tuple(sorted(q)))
        for x, v in T.items():
            cur[x] = v
        if self.watch is not None:
            self.moved += [t for x in T if self.at[x][0] == self.watch]
        F = [set(y for q in Z for y in self.forward(q)) for Z in (A - B, B - A)]
        for y in F[0] - F[1]:
            self.land(y, 0)
        for y in F[1] - F[0]:
            self.land(y, 1)
        self.check = [(i, j) for i, j in F[1] - F[0] if i >= 0 and self.lines[i].hard]
        if t < K:
            self.first |= F[1]

    def run(self, until, stop=False):
        """時刻 until までの変化を全部計算する。stop：watch の形の塊が変わったら、その時刻で止まる"""
        while True:
            t = self.t + 1 if self.now or self.check or self.t < K else self.heap[0][0] if self.heap else until + 1
            if t > until:
                break
            self.tick(t)
            if stop and self.moved:
                until = t; break
        self.done = until

    def prune(self, far=50000):
        """もう使わない記録を捨てる。区間 [a, b) の中で時刻 done の先に要るのは、頭 a に着いた時刻が done - (b - a) - K より後の記録と、その 1 つ前だけ。
        最後の点の先（どこまでも飛ぶ所）では、頭から far 歩の先までを残す。捨てた所には GONE を置くので、あとで必要になれば止まる。run のあいだに呼ぶ。捨てた数を返す"""
        n = 0
        for l in self.lines if self.t > 4 * K else ():
            for a, (h, v) in l.seg.items():
                if len(h) > 32:
                    q = bisect.bisect_left(l.slow, a); u = bisect.bisect_right(h, self.t - (l.slow[q] - a if q < len(l.slow) else far) - 4 * K) - 1
                    if u > 1:                                               # u 番の記録は残す（それより後の時刻の値を決めている）
                        h[:u] = [-FAR]; v[:u] = [GONE]; n += u - 1
        return n

    def seen_at(self, ph):
        """形 watch の塊がいる点（時刻の余り ph）"""
        return [x for (p, i, q), x in self.fkey.items() if i == self.watch and p == ph and self.cur[x]]

    # ---- 読み出し
    def has(self, i, p):
        """時刻 done に、塊 (形 i, 位置 p) が 1 つの塊としているか"""
        ph = self.done % K
        if self.orbit(i) is None:
            x = self.fkey.get((ph, i, tuple(p))); return 0 if x is None else self.cur[x]
        r, m = self.oid[i]; o = self.orbs[r]; q = [int(p[x]) - int(o["off"][m][x]) for x in range(3)]; u, x0 = divmod(q[o["a"]] * o["s"], 15); j = 5 * u + m; l = self.lkey.get((r, q[o["tr"][0]], q[o["tr"][1]], x0, (ph - j) % K))
        if l is None or j < l.lo:
            return 0
        if j in l.node:
            return self.cur[l.node[j]]
        return self.value(l, j, self.done)

    def rows(self, box=None, jmax=None):
        """時刻 done の塊の全部 (形, 位置)。box = (下の角, 上の角) があれば、位置がその中の塊だけ（飛び去った宇宙船は、いくらでも増えるため）。jmax：線ごとの、取り出す j の上限"""
        t = self.done; ph = t % K
        if box is None:
            S, M = [x for x in range(len(self.cur)) if self.ph[x] == ph and self.cur[x]], self.lines
        else:                                                               # 箱の近くの点と線だけを見る
            lo, hi = np.asarray(box[0], np.int64) - 40, np.asarray(box[1], np.int64) + 40; S, M = self.free[ph].close(lo, hi, 0), self.tube.close(lo, hi, 0)
            for l in M:
                y = sorted(int(l.orb["s"] * v[l.ax]) for v in box); S += [l.node[j] for j in l.slow[bisect.bisect_left(l.slow, 5 * (y[0] // 15 - 5)):bisect.bisect_left(l.slow, 5 * (y[1] // 15 + 5))]]
            S = [x for x in S if self.ph[x] == ph and self.cur[x]]
        if jmax is not None:
            S = [x for x in S if not isinstance(self.at[x][0], Line) or self.at[x][1] <= jmax[self.at[x][0].i]]
        out = [np.array([(self.at[x][0], *self.at[x][1]) if not isinstance(self.at[x][0], Line) else (lambda y: (y[0], *y[1]))(self.pos(*self.at[x])) for x in S], np.int64).reshape(-1, 4)]
        for l in M:
            o = l.orb; J = []; j0, j1 = l.lo, FAR if jmax is None else int(jmax[l.i])
            if box is not None:
                if any(not box[0][d] - 40 <= v <= box[1][d] + 40 for d, v in zip(o["tr"], l.tr)):
                    continue
                y = sorted(int(o["s"] * v[l.ax]) for v in box); j0, j1 = 5 * (y[0] // 15 - 3), 5 * (y[1] // 15 + 3)
            for a, (h, v) in l.seg.items():
                q = bisect.bisect_left(l.slow, a); b = l.slow[q] if q < len(l.slow) else FAR
                for u in range(len(h)):
                    if v[u] is GONE:                                        # 捨てた記録。求める範囲にかかっていなければ、見なくてよい
                        x, y = min(b - 1, j1), max(a + t - h[u + 1], a - 1, j0 - 1); x -= (l.ph + x - ph) % K
                        if x > y:
                            GONE.stop()
                    elif v[u]:                                                # 頭に着いた時刻が [h[u], h[u+1]) の宇宙船は、今 a + t - 時刻 にいる
                        x, y = a + t - h[u], a + t - h[u + 1] if u + 1 < len(h) else a - 1; x, y = min(x, b - 1, j1), max(y, a - 1, j0 - 1); x -= (l.ph + x - ph) % K
                        if x > y:
                            J.append(np.arange(x, y, -K))
            if J:
                j = np.concatenate(J); u, m = np.divmod(j, 5); r = np.zeros((len(j), 4), np.int64); r[:, 0] = np.array(o["ids"])[m]; r[:, 1:] = o["off"][m]; r[:, 1 + o["a"]] += o["s"] * (15 * u + l.x0); r[:, 1 + o["tr"][0]] += l.tr[0]; r[:, 1 + o["tr"][1]] += l.tr[1]; out.append(r)
        out = np.concatenate(out)
        return out if box is None else out[((out[:, 1:] >= box[0]) & (out[:, 1:] <= box[1])).all(1)]
