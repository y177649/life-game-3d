"""グライダー銃の部品を SAT（OR-Tools CP-SAT）で探す（CPU）。

mode emitter : 周期 p で、毎周期グライダーを1つ外へ出し続ける形（＝グライダー銃そのもの）
mode eater   : 飛んできたグライダーを消して、自分は元に戻る静物（銃の余計な出力を消す部品）
mode reflector: 飛んできたグライダーの向きを変えて送り出し、自分は元に戻る静物（グライダーの輪を作る部品）。
                dout の x の成分が 0 でなければ、左右に1つずつ出す（グライダーを2つに増やす splitter）

書き方（どちらも同じ考え方）
  箱 B の中のセルは未知（SAT の変数）。B の外は「グライダーがそのまま飛んでいる状態」に固定する。
  B の中と B のすぐ外の1層のセルについて「ルールどおりに次の世代になる」ことを制約にする。
  B のすぐ外の1層は外の決まった状態に一致しなければならないので、
    - 反応が箱の外へ漏れることはない
    - 箱から出ていく（入ってくる）ものは、指定したグライダーだけになる
  emitter : 「p 世代後に箱の中が元に戻る」を加える。外のグライダーの列は p 世代でちょうど1つ分ずれるので、
            解があれば、p 世代ごとにグライダーを1つ出す本物の銃になる。
  eater   : 最初の状態 = 静物 E ＋ 近づいてくるグライダー、N 世代後 = E。
  グライダーの鏡映面（動かない軸 x）について左右対称な解だけを探すこともできる（変数が半分になる）。

見つかった解は、端のない空間で CPU で動かし直して確かめる（check_emitter / check_eater）。

usage:
  python satparts.py emitter OUT.jsonl --rule 4,5/5 --p 16 20 24 --box 6,8,8 --lat 0 1 -1 --secs 600 --workers 4
  python satparts.py eater   OUT.jsonl --rule 4,5/5 --cat 4 5 --N 16 --lat 0 1 -1 --secs 300 --workers 4
  python satparts.py reflector OUT.jsonl --rule 4,5/5 --cat 4 --N 24 --dout 0,-1,-1 0,1,-1 --lat 0 1 -1 --secs 600
  python satparts.py reflector OUT.jsonl --rule 4,5/5 --cat 4 --N 24 --dout -1,1,0 -1,0,1 -1,-1,0 -1,0,-1   # splitter
  python satparts.py minp --rule 4,5/5        # グライダーの列が互いにぶつからない最小の周期
"""
import argparse
import json
import time



def _cp():
    try:
        from ortools.sat.python import cp_model
    except ImportError:   # Windows のスマート アプリ コントロールが pandas を止める PC では、ソルバー本体を直接使う
        import satcore as cp_model
    return cp_model

NB = [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1) if (a, b, c) != (0, 0, 0)]

GLIDERS = {   # 既知の 10 セル・周期 4 のグライダー（Bays）
    "4,5/5": [(0, 0, 0), (0, 0, 1), (1, 0, 2), (1, 1, 0), (1, 1, 1), (2, 0, 2), (2, 1, 0), (2, 1, 1), (3, 0, 0), (3, 0, 1)],
    "5,7/6": [(0, 0, 0), (0, 1, 0), (1, 0, 1), (1, 0, 2), (1, 1, 1), (1, 1, 2), (2, 0, 0), (2, 0, 1), (2, 1, 0), (2, 1, 1)],
}


# ---------------------------------------------------------------- 端のない空間での計算（確認用）
def parse(rule):
    s, b = rule.split("/")
    return frozenset(int(v) for v in s.split(",") if v), frozenset(int(v) for v in b.split(",") if v)


def life(cells, S, B):
    cnt = {}
    for (x, y, z) in cells:
        for dx, dy, dz in NB:
            k = (x + dx, y + dy, z + dz)
            cnt[k] = cnt.get(k, 0) + 1
    out = {k for k, n in cnt.items() if (n in S if k in cells else n in B)}
    if 0 in S:
        out |= {c for c in cells if c not in cnt}
    return out


def evolve(cells, S, B, n):
    s = set(map(tuple, cells))
    for _ in range(n):
        s = life(s, S, B)
    return s


def norm(s):
    m = [min(c[a] for c in s) for a in range(3)]
    return frozenset((c[0] - m[0], c[1] - m[1], c[2] - m[2]) for c in s), tuple(m)


def motion(cells, S, B, pmax=32):
    """(周期, 1周期での移動)"""
    a, ma = norm(cells)
    s = set(map(tuple, cells))
    for t in range(1, pmax + 1):
        s = life(s, S, B)
        if not s:
            return None
        b, mb = norm(s)
        if b == a and mb != ma:
            return t, tuple(mb[i] - ma[i] for i in range(3))
    return None


def canonical(cells, S, B):
    """グライダーの向きをそろえる：動かない軸を x に、動く向きを +y, +z にする"""
    p, d = motion(cells, S, B)
    cells = [list(c) for c in cells]
    for a in range(3):
        if d[a] < 0:
            for c in cells:
                c[a] = -c[a]
    order = sorted(range(3), key=lambda a: (d[a] != 0, a))
    cells = [tuple(c[a] for a in order) for c in cells]
    c0, _ = norm(cells)
    p, d = motion(c0, S, B)
    assert d[0] == 0 and d[1] >= 0 and d[2] >= 0, d
    return sorted(c0), p, d


class Glider:
    def __init__(self, rule, cells=None):
        self.S, self.B = parse(rule)
        cells = cells or GLIDERS[rule]
        self.cells, self.p, self.d = canonical(cells, self.S, self.B)
        self.frames = [evolve(self.cells, self.S, self.B, t) for t in range(self.p)]
        xs = [c[0] for c in self.cells]
        self.xc2 = min(xs) + max(xs)                       # 鏡映面 x = xc2 / 2
        self.sym = all(((self.xc2 - c[0], c[1], c[2]) in f) for f in self.frames for c in f)

    def at(self, tau, off):
        """τ 世代後のグライダー（τ=0 で位相0、基準位置 + off）"""
        q, r = divmod(tau, self.p)
        return {(c[0] + q * self.d[0] + off[0], c[1] + q * self.d[1] + off[1], c[2] + q * self.d[2] + off[2])
                for c in self.frames[r]}


def min_stream_period(g, pmax=64):
    """グライダーの列（p 世代おき）が互いにぶつからない最小の p"""
    for p in range(1, pmax + 1):
        s = set()
        for k in range(4):
            s |= g.at(k * p, (0, 0, 0))
        ok = True
        for t in range(1, 3 * p + 8):
            s = life(s, g.S, g.B)
            exp = set()
            for k in range(4):
                exp |= g.at(k * p + t, (0, 0, 0))
            if s != exp:
                ok = False; break
        if ok:
            return p
    return None


# ---------------------------------------------------------------- SAT の部品
class Model:
    def __init__(self, S, B, L, sym, m=None):
        self.m = m or _cp().CpModel()
        self.S, self.B, self.L, self.sym = S, B, L, sym

    def inB(self, c):
        return 0 <= c[0] < self.L[0] and 0 <= c[1] < self.L[1] and 0 <= c[2] < self.L[2]

    def rep(self, c):
        if self.sym:
            m = self.L[0] - 1 - c[0]
            if m < c[0]:
                return (m, c[1], c[2])
        return c

    def cells(self):
        return [(x, y, z) for x in range(self.L[0]) for y in range(self.L[1]) for z in range(self.L[2])]

    def ring(self):
        X, Y, Z = self.L
        return [(x, y, z) for x in range(-1, X + 1) for y in range(-1, Y + 1) for z in range(-1, Z + 1) if not self.inB((x, y, z))]

    def layer(self):
        """箱の中の1世代分の変数（対称なら半分だけ作り、残りは同じ変数を指す）"""
        v = {}
        for c in self.cells():
            r = self.rep(c)
            if r not in v:
                v[r] = self.m.NewBoolVar("")
            v[c] = v[r]
        return v

    def rule(self, me, nb, nxt):
        """me, nxt, nb の各要素は 0/1 か変数。「me と nb から nxt が決まる」制約を足す。矛盾なら False"""
        S, B = self.S, self.B
        const = sum(x for x in nb if isinstance(x, int))
        vs = [x for x in nb if not isinstance(x, int)]
        f = lambda a, n: 1 if (n in S if a else n in B) else 0
        if not vs and isinstance(me, int):
            v = f(me, const)
            if isinstance(nxt, int):
                return v == nxt
            self.m.Add(nxt == v)
            return True
        n = None
        if vs:
            n = self.m.NewIntVar(const, const + len(vs), "")
            self.m.Add(n == sum(vs) + const)
        rows = []
        for a in ((me,) if isinstance(me, int) else (0, 1)):
            for k in range(const, const + len(vs) + 1):
                v = f(a, k)
                if isinstance(nxt, int) and v != nxt:
                    continue
                row = []
                if not isinstance(me, int):
                    row.append(a)
                if n is not None:
                    row.append(k)
                if not isinstance(nxt, int):
                    row.append(v)
                rows.append(tuple(row))
        if not rows:
            return False
        cols = ([] if isinstance(me, int) else [me]) + ([] if n is None else [n]) + ([] if isinstance(nxt, int) else [nxt])
        self.m.AddAllowedAssignments(cols, sorted(set(rows)))
        return True

    def _sum(self, terms, ubs):
        """terms（0/1 の定数か変数）の和。定数ならそのまま、変数1つならその変数、ほかは新しい整数変数"""
        const = sum(t for t in terms if isinstance(t, int))
        vs = [(t, u) for t, u in zip(terms, ubs) if not isinstance(t, int)]
        if not vs:
            return const, const
        if len(vs) == 1 and const == 0:
            return vs[0]
        hi = const + sum(u for _, u in vs)
        v = self.m.NewIntVar(const, hi, "")
        self.m.Add(v == sum(t for t, _ in vs) + const)
        return v, hi

    def step_hier(self, cur, nxt, out_cur, out_nxt, cells):
        """step と同じ制約を、隣どうしで共有する部分和（z の3つ → y の3列 → x の3面）で書く"""
        def val(st, out, c):
            if self.inB(c):
                return st[c]
            return 1 if c in out else 0
        key = (lambda c: (min(c[0], self.L[0] - 1 - c[0]), c[1], c[2])) if self.sym else (lambda c: c)
        colc, rowc = {}, {}

        def colsum(c):
            k = key(c)
            if k not in colc:
                x, y, z = c
                colc[k] = self._sum([val(cur, out_cur, (x, y, z + d)) for d in (-1, 0, 1)], [1, 1, 1])
            return colc[k]

        def rowsum(c):
            k = key(c)
            if k not in rowc:
                x, y, z = c
                parts = [colsum((x, y + d, z)) for d in (-1, 0, 1)]
                rowc[k] = self._sum([q for q, _ in parts], [u for _, u in parts])
            return rowc[k]

        S, B = self.S, self.B
        done = set()
        for c in cells:
            k = key(c)
            if k in done:
                continue
            done.add(k)
            x, y, z = c
            parts = [rowsum((x + d, y, z)) for d in (-1, 0, 1)]
            q, qhi = self._sum([v for v, _ in parts], [u for _, u in parts])
            me, nx = val(cur, out_cur, c), val(nxt, out_nxt, c)
            qlo = q if isinstance(q, int) else None
            rows = []
            for a in ((me,) if isinstance(me, int) else (0, 1)):
                for t in ((q,) if isinstance(q, int) else range(0, qhi + 1)):
                    n = t - a
                    if n < 0 or n > 26:
                        continue
                    v = 1 if (n in S if a else n in B) else 0
                    if isinstance(nx, int) and v != nx:
                        continue
                    row = ([] if isinstance(me, int) else [a]) + ([] if isinstance(q, int) else [t]) + ([] if isinstance(nx, int) else [v])
                    rows.append(tuple(row))
            if not rows:
                return False
            cols = ([] if isinstance(me, int) else [me]) + ([] if isinstance(q, int) else [q]) + ([] if isinstance(nx, int) else [nx])
            if cols:
                self.m.AddAllowedAssignments(cols, sorted(set(rows)))
        return True

    # ---- 節（OR の制約）だけで書く版：数を「k 個以上か」の真偽値の列（単項表現）で持ち、隣どうしで共有する
    def clause(self, lits):
        out = []
        for l in lits:
            if l is True:
                return True
            if l is False:
                continue
            out.append(l)
        if not out:
            return False
        self.m.AddBoolOr(out)
        return True

    @staticmethod
    def neg(l):
        return (not l) if isinstance(l, bool) else l.Not()

    def merge(self, A, B, T):
        """単項表現 A, B（A[k-1] = 「k 個以上」）の和を、T で打ち切った単項表現で返す"""
        p, q = len(A), len(B)
        r = min(p + q, T)
        if r == 0:
            return []
        lo = sum(1 for x in A if x is True) + sum(1 for x in B if x is True)
        C = [True if k <= lo else self.m.NewBoolVar("") for k in range(1, r + 1)]
        a = lambda i: True if i == 0 else (A[i - 1] if i <= p else False)
        b = lambda j: True if j == 0 else (B[j - 1] if j <= q else False)
        c = lambda k: True if k == 0 else (C[k - 1] if k <= r else False)
        for i in range(p + 1):
            for j in range(q + 1):
                if i + j >= 1:
                    if not self.clause([self.neg(a(i)), self.neg(b(j)), c(min(i + j, r))]):
                        self.bad = True
                if i + j + 1 <= r:
                    if not self.clause([a(i + 1), b(j + 1), self.neg(c(i + j + 1))]):
                        self.bad = True
        while C and C[-1] is False:
            C.pop()
        return C

    def step_cnf(self, cur, nxt, out_cur, out_nxt, cells):
        def val(st, out, c):
            if self.inB(c):
                v = st[c]
                return v if not isinstance(v, int) else bool(v)
            return c in out
        S, B = self.S, self.B
        T = max(S | B) + 2
        key = (lambda c: (min(c[0], self.L[0] - 1 - c[0]), c[1], c[2])) if self.sym else (lambda c: c)
        colc, rowc = {}, {}
        unary1 = lambda v: [] if v is False else [v]

        def colsum(c):
            k = key(c)
            if k not in colc:
                x, y, z = c
                u = [unary1(val(cur, out_cur, (x, y, z + d))) for d in (-1, 0, 1)]
                colc[k] = self.merge(self.merge(u[0], u[1], T), u[2], T)
            return colc[k]

        def rowsum(c):
            k = key(c)
            if k not in rowc:
                x, y, z = c
                u = [colsum((x, y + d, z)) for d in (-1, 0, 1)]
                rowc[k] = self.merge(self.merge(u[0], u[1], T), u[2], T)
            return rowc[k]

        self.bad = False
        done = set()
        for c in cells:
            k = key(c)
            if k in done:
                continue
            done.add(k)
            x, y, z = c
            u = [rowsum((x + d, y, z)) for d in (-1, 0, 1)]
            Q = self.merge(self.merge(u[0], u[1], T), u[2], T)
            me, nx = val(cur, out_cur, c), val(nxt, out_nxt, c)
            q = lambda v: True if v == 0 else (Q[v - 1] if v <= len(Q) else False)
            for a in (0, 1):
                if isinstance(me, bool) and me != bool(a):
                    continue
                for v in range(0, min(len(Q), T) + 1):
                    n = v - a
                    f = (0 <= n and (n in S if a else n in B)) and v < T
                    lits = [] if isinstance(me, bool) else [me.Not() if a else me]
                    lits += [self.neg(q(v)), q(v + 1)]
                    lits.append(nx if f else self.neg(nx))
                    if not self.clause(lits):
                        return False
            if self.bad:
                return False
        return True

    def step(self, cur, nxt, out_cur, out_nxt, cells):
        if getattr(self, "enc", "hier") == "cnf":
            return self.step_cnf(cur, nxt, out_cur, out_nxt, cells)
        if getattr(self, "hier", True):
            return self.step_hier(cur, nxt, out_cur, out_nxt, cells)
        return self.step_flat(cur, nxt, out_cur, out_nxt, cells)

    def step_flat(self, cur, nxt, out_cur, out_nxt, cells):
        """cur, nxt: 箱の中の dict。out_cur, out_nxt: 箱の外の生きたセルの集合。cells の各セルに制約を足す"""
        def val(st, out, c):
            if self.inB(c):
                return st[c]
            return 1 if c in out else 0
        done = set()
        for c in cells:
            r = (min(c[0], self.L[0] - 1 - c[0]), c[1], c[2]) if self.sym else c   # 対称なら片側だけ
            if r in done:
                continue
            done.add(r)
            nb = [val(cur, out_cur, (c[0] + a, c[1] + b, c[2] + e)) for a, b, e in NB]
            if not self.rule(val(cur, out_cur, c), nb, val(nxt, out_nxt, c)):
                return False
        return True


def solve(M, secs, workers):
    s = _cp().CpSolver()
    s.parameters.max_time_in_seconds = secs
    s.parameters.num_workers = workers
    st = s.Solve(M.m)
    return s, s.StatusName(st)


def extent(g):
    return [max(c[a] for f in g.frames for c in f) + 1 for a in range(3)]


# ---------------------------------------------------------------- emitter（銃そのもの）
def emitter(g, p, L, lat, sym, secs, workers, through=False):
    """箱 L の中で、周期 p でグライダーを1つずつ +y+z の向きへ出す形を探す。lat = グライダーの通り道の横ずれ（y と z の差）"""
    wx, wy, wz = extent(g)
    sym = sym and g.sym
    if sym and (L[0] - 1 - g.xc2) % 2:
        return None, "BAD_SYM"
    ox = (L[0] - 1 - g.xc2) // 2 if sym else (L[0] - wx) // 2
    if sym:
        assert all((L[0] - 1 - c[0], c[1], c[2]) in g.at(0, (ox, 0, 0)) for c in g.at(0, (ox, 0, 0)))
    oy, oz = L[1] - wy - max(0, -lat), L[2] - wz - max(0, lat)
    off = (ox, oy, oz)
    if oy < 0 or oz < 0 or not all(0 <= c[a] < L[a] for c in g.at(0, off) for a in range(3)):
        return None, "BAD_BOX"
    M = Model(g.S, g.B, L, sym)
    X, Y, Z = L
    near = {(x, y, z) for x in range(-2, X + 2) for y in range(-2, Y + 2) for z in range(-2, Z + 2) if not M.inB((x, y, z))}
    vmin = min(v for v in g.d if v > 0)
    K = (max(L) + 12) * g.p // (p * vmin) + 3
    out = []
    for t in range(p + 1):
        s = set()
        for k in range(-K if through else 0, K):   # through は確認用（上流からもグライダーが来る＝自明な解がある）
            if t + k * p >= 0 or through:
                s |= g.at(t + k * p, off) & near
        out.append(s)
    layers = [M.layer() for _ in range(p)]
    layers.append(layers[0])                  # p 世代後 = 最初
    cells = M.cells() + M.ring()
    for t in range(p):
        if not M.step(layers[t], layers[t + 1], out[t], out[t + 1], cells):
            return None, "TRIVIAL_UNSAT"
    s, status = solve(M, secs, workers)
    if status not in ("OPTIMAL", "FEASIBLE"):
        return None, status
    core = sorted(c for c in M.cells() if s.Value(layers[0][c]))
    return {"core": core, "offset": off}, status


def check_emitter(g, p, L, core, off, nper=10):
    """端のない空間で core ＋ 既に出たグライダーを動かし、p 世代ごとに箱の中が元に戻り、グライダーが1つずつ増えるか"""
    inB = lambda c: 0 <= c[0] < L[0] and 0 <= c[1] < L[1] and 0 <= c[2] < L[2]
    K = 3
    core_set = set(map(tuple, core))
    s = set(core_set)
    for k in range(1, K + 1):
        s |= {c for c in g.at(k * p, off) if not inB(c)}
    for n in range(1, nper + 1):
        s = evolve(s, g.S, g.B, p)
        inside = {c for c in s if inB(c)}
        outside = {c for c in s if not inB(c)}
        exp = set()
        for k in range(1, K + n + 1):
            exp |= {c for c in g.at(k * p, off) if not inB(c)}
        if inside != core_set or outside != exp:
            return False
    return True


# ---------------------------------------------------------------- eater（グライダーを食べる静物）
def eater(g, cs, N, lat, sym, secs, workers, kmax=40, gap=3, banned=()):
    """一辺 cs の箱 C の中の静物 E に、+y+z へ進むグライダーを当てる。N 世代後に E だけが残る形を探す。
    banned: これまでに見つけた E（同じものを除く）"""
    m2 = 2
    wx, wy, wz = extent(g)
    sym = sym and g.sym
    csx = cs
    if sym:
        # 箱の中心 = グライダーの鏡映面 = C の中心 になるよう、x の幅の偶奇をそろえる（ずれると対称の扱いが壊れる）
        par = (1 + g.xc2) % 2
        if csx % 2 != par:
            csx += 1
    L = [max(csx, wx) + 2 * m2, cs + 2 * m2 + wy + gap, cs + 2 * m2 + wz + gap]
    if sym and (L[0] - 1 - g.xc2) % 2:
        L[0] += 1
    L = tuple(L)
    clo = ((L[0] - csx) // 2, wy + gap + m2, wz + gap + m2)
    C = [(x, y, z) for x in range(clo[0], clo[0] + csx) for y in range(clo[1], clo[1] + cs) for z in range(clo[2], clo[2] + cs)]
    if sym:
        assert all((L[0] - 1 - c[0], c[1], c[2]) in set(C) for c in C)
    Cset = set(C)
    ox = (L[0] - 1 - g.xc2) // 2 if sym else (L[0] - wx) // 2
    # グライダーの通り道（+y+z）が C の中心を通るように置き、y と z の差を lat ずらす。最初は C から gap 以上離す
    best = None
    for s in range(-20, 21):
        off = (ox, clo[1] + cs // 2 - wy // 2 - 8 + s, clo[2] + cs // 2 - wz // 2 - 8 + s - lat)
        g0 = g.at(0, off)
        dist = min(max(abs(a[0] - b[0]), abs(a[1] - b[1]), abs(a[2] - b[2])) for a in g0 for b in C)
        if dist >= gap and all(c[1] < clo[1] or c[2] < clo[2] for c in g0):
            best = off
    if best is None:
        return None, "BAD_PLACE"
    off = best
    g0 = g.at(0, off)
    M = Model(g.S, g.B, L, sym)
    X, Y, Z = L
    entry = {(x, y, z) for x in range(-2, X + 2) for y in range(-2, Y + 2) for z in range(-2, Z + 2)
             if not M.inB((x, y, z)) and (y < 0 or z < 0)}
    out = [g.at(t, off) & entry for t in range(N + 1)]
    E = {}
    for c in C:
        r = M.rep(c)
        if r not in E:
            E[r] = M.m.NewBoolVar("")
        E[c] = E[r]
    first = {c: (E[c] if c in Cset else (1 if c in g0 else 0)) for c in M.cells()}
    last = {c: (E[c] if c in Cset else 0) for c in M.cells()}
    layers = [first] + [M.layer() for _ in range(N - 1)] + [last]
    cells = M.cells() + M.ring()
    for t in range(N):
        if not M.step(layers[t], layers[t + 1], out[t], out[t + 1], cells):
            return None, "TRIVIAL_UNSAT"
    # E は静物（ほかに何もない空間で）
    near_c = [(x, y, z) for x in range(clo[0] - 1, clo[0] + csx + 1) for y in range(clo[1] - 1, clo[1] + cs + 1)
              for z in range(clo[2] - 1, clo[2] + cs + 1)]
    if not M.step(last, last, set(), set(), near_c):
        return None, "TRIVIAL_UNSAT"
    uniq = list({id(v): v for v in E.values()}.values())
    M.m.AddBoolOr(uniq)
    M.m.Add(sum(E[c] for c in C) <= kmax)
    for sol in banned:
        sol = set(map(tuple, sol))
        M.m.AddBoolOr([(E[c].Not() if c in sol else E[c]) for c in C])
    s, status = solve(M, secs, workers)
    if status not in ("OPTIMAL", "FEASIBLE"):
        return None, status
    cat = sorted(c for c in C if s.Value(E[c]))
    return {"catalyst": cat, "glider": sorted(g0), "box": list(L)}, status


def check_eater(g, cat, glider, steps=200):
    """静物 cat にグライダーを当て、cat だけが残るか（端のない空間）"""
    c0 = set(map(tuple, cat))
    if life(c0, g.S, g.B) != c0:
        return False
    s = evolve(c0 | set(map(tuple, glider)), g.S, g.B, steps)
    return s == c0


# ---------------------------------------------------------------- reflector（グライダーの向きを変える静物）
def reflector(g, cs, N, lat, dout, sym, secs, workers, kmax=40, gap=3, banned=()):
    """静物 E に +y+z へ進むグライダーを当て、N 世代後に E が元に戻り、残りが dout（4 世代あたりの移動）へ
    進む物体になる形を探す。最後の 4 世代で「C から 3 以上離れた場所の状態が、4 世代でちょうど dout ずれる」ことを課す。
    対称のとき dout は x が小さい側の物体の向き。x の成分が 0 でなければ、x が大きい側には鏡映の向き（x の符号が逆）へ
    もう1つ出ていく＝グライダーを2つに増やす形（splitter）になる。"""
    m2 = 2
    wx, wy, wz = extent(g)
    sym = sym and g.sym
    csx = cs
    if sym:
        par = (1 + g.xc2) % 2
        if csx % 2 != par:
            csx += 1
    out_m = 8                                  # 出ていく側の余白（C から 3 離れ、グライダー1つ分が入る）
    ent = wy + gap + m2 + 2                    # 入ってくる側の余白
    ey = out_m if dout[1] < 0 else m2         # 入ってくる側（-y）にも出ていく場合は余白を広げる
    ez = out_m if dout[2] < 0 else m2
    xm = out_m if dout[0] != 0 else m2          # x の向きへ出ていくなら x の両側にも余白
    L = [max(csx, wx) + 2 * xm, max(ent, ey) + cs + (out_m if dout[1] > 0 else m2),
         max(ent, ez) + cs + (out_m if dout[2] > 0 else m2)]
    if dout[0] != 0 and not sym:
        return None, "BAD_DIR"                 # 対称でないときは x の向きは扱わない
    if sym and (L[0] - 1 - g.xc2) % 2:
        L[0] += 1
    L = tuple(L)
    clo = ((L[0] - csx) // 2, max(ent, ey), max(ent, ez))
    chi = (clo[0] + csx, clo[1] + cs, clo[2] + cs)
    C = [(x, y, z) for x in range(clo[0], chi[0]) for y in range(clo[1], chi[1]) for z in range(clo[2], chi[2])]
    Cset = set(C)
    ox = (L[0] - 1 - g.xc2) // 2 if sym else (L[0] - wx) // 2
    best = None
    for s_ in range(-30, 31):
        off = (ox, clo[1] + cs // 2 - wy // 2 - 8 + s_, clo[2] + cs // 2 - wz // 2 - 8 + s_ - lat)
        g0 = g.at(0, off)
        dist = min(max(abs(a[0] - b[0]), abs(a[1] - b[1]), abs(a[2] - b[2])) for a in g0 for b in C)
        if dist >= gap and all(c[1] < clo[1] or c[2] < clo[2] for c in g0):
            best = off
    if best is None:
        return None, "BAD_PLACE"
    off = best
    g0 = g.at(0, off)
    M = Model(g.S, g.B, L, sym)
    X, Y, Z = L
    entry = {(x, y, z) for x in range(-2, X + 2) for y in range(-2, Y + 2) for z in range(-2, Z + 2)
             if not M.inB((x, y, z)) and (y < 0 or z < 0)}
    out = [g.at(t, off) & entry for t in range(N + 1)]
    if out[N]:
        return None, "BAD_PLACE"
    E = {}
    for c in C:
        r = M.rep(c)
        if r not in E:
            E[r] = M.m.NewBoolVar("")
        E[c] = E[r]
    first = {c: (E[c] if c in Cset else (1 if c in g0 else 0)) for c in M.cells()}
    layers = [first] + [M.layer() for _ in range(N)]
    cells = M.cells() + M.ring()
    for t in range(N):
        if not M.step(layers[t], layers[t + 1], out[t], out[t + 1], cells):
            return None, "TRIVIAL_UNSAT"
    bdist = lambda c: max(max(clo[a] - c[a], c[a] - (chi[a] - 1), 0) for a in range(3))
    nearC = [c for c in M.cells() if bdist(c) <= 2]
    far = [c for c in M.cells() if bdist(c) >= 3]
    for t in (N - 4, N):                      # 最後の 4 世代は、C の近くは E のまま
        for c in nearC:
            if M.rep(c) == c:
                M.m.Add(layers[t][c] == (E[c] if c in Cset else 0))
    for c in far:                             # 遠くの物体は 4 世代で dout だけ進む
        if M.rep(c) != c:
            continue
        src = (c[0] - dout[0], c[1] - dout[1], c[2] - dout[2])
        v = layers[N - 4][src] if M.inB(src) else 0
        M.m.Add(layers[N][c] == v)
    farv = list({id(layers[N - 4][c]): layers[N - 4][c] for c in far}.values())
    M.m.AddBoolOr(farv)                       # 何かが出ていく
    M.m.Add(sum(layers[N - 4][c] for c in far) <= 24)
    near_c = [(x, y, z) for x in range(clo[0] - 1, chi[0] + 1) for y in range(clo[1] - 1, chi[1] + 1) for z in range(clo[2] - 1, chi[2] + 1)]
    still = {c: (E[c] if c in Cset else 0) for c in M.cells()}
    if not M.step(still, still, set(), set(), near_c):
        return None, "TRIVIAL_UNSAT"
    uniq = list({id(v): v for v in E.values()}.values())
    M.m.AddBoolOr(uniq)
    M.m.Add(sum(E[c] for c in C) <= kmax)
    for sol in banned:
        sol = set(map(tuple, sol))
        M.m.AddBoolOr([(E[c].Not() if c in sol else E[c]) for c in C])
    s, status = solve(M, secs, workers)
    if status not in ("OPTIMAL", "FEASIBLE"):
        return None, status
    cat = sorted(c for c in C if s.Value(E[c]))
    return {"catalyst": cat, "glider": sorted(g0), "box": list(L), "dout": list(dout)}, status


def clusters(cells, dist=2):
    """距離 dist 以内でつながるセルを1つの物体にまとめる"""
    cells = list(map(tuple, cells)); left = set(cells); out = []
    while left:
        st = [left.pop()]; grp = set(st)
        while st:
            c = st.pop()
            for q in list(left):
                if max(abs(q[0] - c[0]), abs(q[1] - c[1]), abs(q[2] - c[2])) <= dist:
                    left.discard(q); grp.add(q); st.append(q)
        out.append(grp)
    return out


def check_reflector(g, cat, glider, steps=120):
    """端のない空間で動かし、触媒が元に戻って、残りが進む物体（1つ以上）になるか。物体ごとに周期と移動を返す"""
    c0 = set(map(tuple, cat))
    if life(c0, g.S, g.B) != c0:
        return {"ok": False, "why": "触媒が静物でない"}
    s = evolve(c0 | set(map(tuple, glider)), g.S, g.B, steps)
    if not c0 <= s:
        return {"ok": False, "why": "触媒が戻らない"}
    rest = s - c0
    if not rest:
        return {"ok": False, "why": "何も出ない（eater）"}
    objs = []
    for grp in clusters(rest):
        m = motion(grp, g.S, g.B)
        if not m:
            return {"ok": False, "why": f"残りの {len(grp)} セルの塊が進む物体でない"}
        objs.append({"period": m[0], "move": list(m[1]), "cells": len(grp),
                     "same_dir": list(m[1]) == [v * m[0] // g.p for v in g.d]})
    return {"ok": True, "objects": objs, "n": len(objs)}


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["emitter", "eater", "reflector", "minp"])
    ap.add_argument("out", nargs="?")
    ap.add_argument("--rule", default="4,5/5")
    ap.add_argument("--p", type=int, nargs="*", default=None, help="emitter の周期（省略時は最小の周期から 8 個）")
    ap.add_argument("--box", nargs="*", default=["6,8,8"], help="emitter の箱 x,y,z（複数可）")
    ap.add_argument("--lat", type=int, nargs="*", default=[0, 1, -1, 2, -2])
    ap.add_argument("--cat", type=int, nargs="*", default=[4, 5])
    ap.add_argument("--N", type=int, nargs="*", default=[16])
    ap.add_argument("--secs", type=float, default=600)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--nosym", action="store_true")
    ap.add_argument("--dout", nargs="*", default=["0,-1,-1", "0,1,-1", "0,-1,1"], help="reflector: 出ていく向き（4 世代あたり）")
    ap.add_argument("--maxsol", type=int, default=3, help="eater: 1つの設定で探す解の数（見つけた解を除いて探し直す）")
    ap.add_argument("--enc", default="hier", choices=["hier", "cnf", "flat"], help="制約の書き方")
    a = ap.parse_args()
    g = Glider(a.rule)
    pmin = min_stream_period(g)
    if a.mode == "minp":
        print(a.rule, "glider", g.cells, "period", g.p, "move", g.d, "symmetric", g.sym, "min stream period", pmin)
        return
    sym = not a.nosym
    Model.enc = a.enc
    Model.hier = a.enc != "flat"

    def record(rec):
        with open(a.out, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(time.strftime("%H:%M:%S"), json.dumps({k: v for k, v in rec.items() if k not in ("core", "catalyst", "glider")},
                                                     ensure_ascii=False), flush=True)

    if a.mode == "emitter":
        ps = a.p or list(range(pmin, pmin + 8))
        for box in a.box:
            L = tuple(int(v) for v in box.split(","))
            for p in ps:
                if p < pmin:
                    continue
                for lat in a.lat:
                    t0 = time.time()
                    r, status = emitter(g, p, L, lat, sym, a.secs, a.workers)
                    rec = {"mode": "emitter", "rule": a.rule, "p": p, "box": list(L), "lat": lat, "sym": sym and g.sym,
                           "status": status, "secs": round(time.time() - t0, 1), "enc": a.enc}
                    if r:
                        rec.update(r)
                        rec["check"] = check_emitter(g, p, L, r["core"], r["offset"])
                    record(rec)
    elif a.mode == "reflector":
        for cs in a.cat:
            for N in a.N:
                for dstr in a.dout:
                    dout = tuple(int(v) for v in dstr.split(","))
                    for lat in a.lat:
                        banned = []
                        for k in range(a.maxsol):
                            t0 = time.time()
                            r, status = reflector(g, cs, N, lat, dout, sym, a.secs, a.workers, banned=banned)
                            rec = {"mode": "reflector", "rule": a.rule, "cat": cs, "N": N, "dout": list(dout), "lat": lat,
                                   "sym": sym and g.sym, "status": status, "secs": round(time.time() - t0, 1), "enc": a.enc}
                            if r:
                                rec.update(r)
                                rec["cells"] = len(r["catalyst"])
                                rec["check"] = check_reflector(g, r["catalyst"], r["glider"])
                                banned.append(r["catalyst"])
                            record(rec)
                            if not r:
                                break
    else:
        for cs in a.cat:
            for N in a.N:
                for lat in a.lat:
                    banned = []
                    for k in range(a.maxsol):
                        t0 = time.time()
                        r, status = eater(g, cs, N, lat, sym, a.secs, a.workers, banned=banned)
                        rec = {"mode": "eater", "rule": a.rule, "cat": cs, "N": N, "lat": lat, "sym": sym and g.sym,
                               "status": status, "secs": round(time.time() - t0, 1), "enc": a.enc}
                        if r:
                            rec.update(r)
                            rec["cells"] = len(r["catalyst"])
                            rec["check"] = check_eater(g, r["catalyst"], r["glider"])
                            banned.append(r["catalyst"])
                        record(rec)
                        if not r:
                            break


if __name__ == "__main__":
    main()
