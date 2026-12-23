#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""3,6/5 のカウンター機械の配線を、作者のプログラムを使わずに確かめる（一から書いた版）。

使い方:
    python -X utf8 wiring_check.py SEARCH_DIR [--out result.json] [--u22 6] [--u22-frames 50] [--no-mutants]

    SEARCH_DIR  リポジトリの search/ フォルダ（読むだけ）
    --u22 K     U22 を動かす入力の数（0 なら動かさない）

読むもの: runs/logic_3-6-5_*_layout*.json.gz と runs/logic_3-6-5_spec.json.gz だけ。
docs/PROOF_TURING.md の補題 4〜7 の文章だけを頼りに書いた。

配置のファイルの読み方（文書に説明がなく、値から推定した）:
    L[名前] = [向き d, 時刻 t, 点 q]
        枠 s の宇宙船は、時刻 T に、位相 T - t - 48 s のセルを q だけずらした所にいる。
    kill = [消す列, 目盛り a, 消される列, 目盛り b, 枠のずれ m]
        消す列の枠 s が、消される列の枠 s + m を消す。
        目盛りは、その列の点 q から衝突までの距離を 15 マスで割ったもの（端数の決め方は書かれていない）。
        衝突の種類の番号は書かれていないので、spec の 731 種類の全部と重ねて探す。
    N = 1 コマの枠数、prog = 命令表、base = 部品の基準点と時刻、pat = 型、regs = カウンター

確かめること:
    1. 衝突ごとの枠のずれを 3 通りで求め、記録と比べる
       (a) 通る時刻の差  (b) spec の衝突の種類との重ね合わせ  (c) 規則で直接計算
    2. 列どうしの間隔、決めていない衝突がないこと、消される場所が消す場所より手前にあること
    3. 中継をたどって消した論理式と、補題 6 の表との比較
    4. 衝突を起きる時刻の順に 1 つずつ処理する計算と、命令表の素直な解釈の比較
       （どの命令か・判定の結果・±1・数・止まる合図を、コマごとに全部比べる）
    5. わざと壊した配線（衝突を 1 つなくす、枠を 1 つずらす）が、4 か 1・2 で不合格になること
"""
import argparse, collections, gzip, itertools, json, math, os, random, re, sys, time
import numpy as np
from numba import njit

SLOT = 48                       # 1 枠の世代数
INPUTS = ('A0', 'A1', 'W0', 'W1', 'W2')
PAT0 = 140                      # 型の 0 が、コマの何枠目か（文書の「27〜209 枠目」から）
QUIET = 7                       # START より前に回しておくコマの数
LIVE = -3                       # これより前のコマでは、U を「いる」、型の輪を型のとおりに固定する（静かな値）


def load(path):
    with gzip.open(path, 'rt', encoding='utf-8') as f:
        return json.load(f)


def axis(d):
    """向き d の (軸の番号, 符号)。"""
    i = next(k for k in range(3) if d[k])
    return i, d[i]


# ---------------------------------------------------------------- 規則の計算
@njit(cache=True)
def _step(cells, n, cnt, alive, touched, S):
    """1 世代進める。cells は 1 次元の番号の並び。範囲は呼ぶ側で広く取ってある。"""
    nt = 0
    for i in range(n):
        alive[cells[i]] = 1
    for i in range(n):
        c = cells[i]
        for dx in range(-1, 2):
            for dy in range(-1, 2):
                for dz in range(-1, 2):
                    p = c + (dx * S + dy) * S + dz
                    if cnt[p] == 0:
                        touched[nt] = p
                        nt += 1
                    cnt[p] += 1          # 自分も数えるので、生きたセルは 1 多い
    m = 0
    for i in range(nt):
        p = touched[i]
        k = cnt[p]
        if (alive[p] and (k == 4 or k == 7)) or (not alive[p] and k == 5):
            cells[m] = p
            m += 1
        cnt[p] = 0
    for i in range(nt):
        alive[touched[i]] = 0
    return m


class Life:
    """1 辺 S の箱の中で、生きたセルの一覧だけを進める計算。箱の端に近づいたら止まる。"""
    def __init__(self, S=400):
        self.S = S
        self.cnt = np.zeros(S ** 3, np.uint8)
        self.alive = np.zeros(S ** 3, np.uint8)
        self.cells = np.zeros(200000, np.int64)
        self.touched = np.zeros(2000000, np.int64)
        self.n = 0

    def put(self, xyz):
        a = np.unique(np.asarray(xyz, np.int64) + self.S // 2, axis=0)
        assert a.min() > 1 and a.max() < self.S - 2
        self.n = len(a)
        self.cells[:self.n] = (a[:, 0] * self.S + a[:, 1]) * self.S + a[:, 2]

    def step(self):
        self.n = _step(self.cells, self.n, self.cnt, self.alive, self.touched, self.S)
        assert self.n < 60000

    def get(self):
        c, S = self.cells[:self.n], self.S
        a = np.stack([c // (S * S), c // S % S, c % S], 1)
        assert self.n == 0 or (a.min() > 1 and a.max() < S - 2), '箱が足りない'
        return set(map(tuple, (a - S // 2).tolist()))


def ship_phases(spec):
    """6 方向の、位相 0〜19 のセル。20 世代で 15 マス進むことも確かめる。"""
    out = {}
    life = Life(80)
    for s in spec['ship']:
        d = tuple(s['d'])
        life.put(s['cells'])
        ph = []
        for _ in range(20):
            ph.append(np.array(sorted(life.get())))
            life.step()
        assert life.get() == {tuple(c + 15 * e for c, e in zip(x, d)) for x in s['cells']}
        out[d] = ph
    return out


def ship_at(ph, line, s, T):
    """列 line の枠 s の宇宙船の、時刻 T のセル。"""
    d, t, q = line
    p = T - t - SLOT * s
    return ph[tuple(d)][p % 20] + np.array(q) + 15 * (p // 20) * np.array(d)


# ---------------------------------------------------------------- 衝突
def cross_times(la, lb):
    """2 本の直角な列の、枠 0 の宇宙船の中心が、交わる所を通る時刻 (a, b)。"""
    r = []
    for u, v in ((la, lb), (lb, la)):
        i, g = axis(u[0])
        # 宇宙船は進む向きに 9 マス（中心 4）、横に 6 マス（中心 2.5）
        r.append(u[1] + g * (v[2][i] + 2.5 - u[2][i] - 4) / 0.75)
    return r


def turned_kinds(spec, ph):
    """spec の衝突の種類を、立方体の 48 通りの対称移動で写したもの。

    spec の種類は決まった向きの組だけなので、写してから配置と重ねる。対称移動 R で写した宇宙船が、
    向き R d の宇宙船をずらしたものと、位相 0〜19 の全部で一致することを確かめて、そのずれを使う。
    返すのは {(消す側の向き, 消される側の向き): [種類, ...]}。
    """
    out = collections.defaultdict(list)
    for perm in itertools.permutations(range(3)):
        for sg in itertools.product((1, -1), repeat=3):
            R = np.zeros((3, 3), np.int64)
            for i in range(3):
                R[i, perm[i]] = sg[i]
            off = {}
            for d in ph:
                e = tuple((R @ np.array(d)).tolist())
                k = {tuple(((x @ R.T).min(0) - y.min(0)).tolist()) for x, y in zip(ph[d], ph[e])}
                assert len(k) == 1, '宇宙船が対称移動で写らない'
                off[d] = (e, np.array(k.pop()))
                assert all(set(map(tuple, (x @ R.T - off[d][1]).tolist())) == set(map(tuple, y.tolist()))
                           for x, y in zip(ph[d], ph[e]))
            f = lambda ln: [off[tuple(ln[0])][0], ln[1], (R @ np.array(ln[2]) + off[tuple(ln[0])][1]).tolist()]
            for k in spec['kinds']:
                a, b = f(k['killer']), f(k['victim'])
                out[a[0], b[0]].append(dict(id=k['id'], ok=k['ok'], shift=k['shift'], killer=a, victim=b))
    return out


def shift_from_kind(kind, la, lb):
    """spec の衝突の種類を la, lb に重ね、枠のずれを求める。重ならなければ None。"""
    (da, tk, qk), (db, tv, qv) = kind['killer'], kind['victim']
    if list(da) != list(la[0]) or list(db) != list(lb[0]):
        return None
    ia, ga = axis(da); ib, gb = axis(db); c = 3 - ia - ib
    ea = [x - y for x, y in zip(la[2], qk)]     # a を重ねるずれ（a の軸の向きは 15 の倍数の自由がある）
    eb = [x - y for x, y in zip(lb[2], qv)]
    if ea[c] != eb[c]:
        return None
    na, ra = divmod(ga * (ea[ia] - eb[ia]), 15)
    nb, rb = divmod(gb * (eb[ib] - ea[ib]), 15)
    if ra or rb:
        return None
    m, r = divmod((la[1] - tk - 20 * na) - (lb[1] - tv - 20 * nb), SLOT)
    return None if r else kind['shift'] + m


def simulate_crossing(life, ph, la, lb, m, wide=2):
    """衝突を規則で直接計算する。a は枠 0 だけ、b は枠 m-wide〜m+wide。

    (消えた枠の一覧, a が無傷か, 余分なセルがないか) を返す。
    """
    Tb = cross_times(la, lb)[1] + SLOT * m
    T0 = int(Tb) - SLOT * wide - 60
    T1 = int(Tb) + SLOT * wide + 70
    ia, _ = axis(la[0]); ib, _ = axis(lb[0]); c = 3 - ia - ib
    o = np.zeros(3, np.int64)
    o[ia] = lb[2][ia]; o[ib] = la[2][ib]; o[c] = la[2][c]
    slots = range(m - wide, m + wide + 1)
    life.put(np.concatenate([ship_at(ph, la, 0, T0) - o] + [ship_at(ph, lb, s, T0) - o for s in slots]))
    for _ in range(T1 - T0):
        life.step()
    end = life.get()
    f = lambda ln, s: set(map(tuple, (ship_at(ph, ln, s, T1) - o).tolist()))
    A = f(la, 0)
    B = {s: f(lb, s) for s in slots}
    gone = [s for s in slots if not B[s] <= end]
    want = set(A)
    for s in slots:
        if s not in gone:
            want |= B[s]
    return gone, A <= end, end == want


def check_crossings(D, kinds, ph, life):
    """衝突の全部について、枠のずれを 3 通りで求めて記録と比べる。"""
    L, used = D['L'], set()
    r = collections.Counter(衝突=len(D['kill']))
    bad, dts, frac = [], [], []
    for a, pa, b, pb, m in D['kill']:
        la, lb = L[a], L[b]
        ta, tb = cross_times(la, lb)
        near = round((ta - tb) / SLOT)              # 中心が通る時刻がいちばん近い枠
        first = math.ceil((ta - tb) / SLOT - 1e-9)          # 消す側のあとに、はじめて通る枠
        dts.append(tb + SLOT * m - ta)
        for u, v, p in ((la, lb, pa), (lb, la, pb)):
            i, g = axis(u[0])
            frac.append(g * (v[2][i] - u[2][i]) / 15 - p)
        fit = [(k, shift_from_kind(k, la, lb)) for k in kinds[tuple(la[0]), tuple(lb[0])]]
        fit = [(k, x) for k, x in fit if x is not None]
        s2 = {x for k, x in fit}
        s2 = s2.pop() if len(s2) == 1 else sorted(s2)
        good = [k['id'] for k, x in fit if k['ok']]
        used |= set(good)
        gone, okA, clean = simulate_crossing(life, ph, la, lb, m)
        r['いちばん近い枠と同じ'] += near == m
        r['消す側の次に通る枠と同じ'] += first == m
        r['種類の表でも同じ'] += s2 == m
        r['使ってよい種類だけに重なる'] += len(good) == len(fit) > 0
        same = okA and clean and gone == [m]
        r['直接の計算でも同じ'] += same
        if not (first == m == s2 and same and len(good) == len(fit) > 0):
            bad.append([a, pa, b, pb, m, near, first, s2, gone, okA, clean])
    r['枠のずれが N の倍数'] = sum(x[4] % D['N'] == 0 for x in D['kill'])
    r = dict(r)
    r['重なった種類の数'] = len(used)
    r['時刻の差の範囲（世代）'] = [min(dts), max(dts)]
    r['目盛りの端数の範囲'] = [round(min(frac), 3), round(max(frac), 3)]
    r['食いちがい'] = bad
    return r


# ---------------------------------------------------------------- 間隔
def module_of(name):
    """カウンターの部品の列なら、カウンターの番号。"""
    x = re.fullmatch(r'(?:T|A[01]|W[012]|L[01]|K[01]_\d+)\.(\d+)', name)
    return int(x.group(1)) if x else None


def check_spacing(D, ph):
    """決めた衝突と部品の中のほかの、すべての組の間隔。列は両方向に限りなく延ばす。"""
    L, names = D['L'], list(D['L'])
    n = len(names)
    lo, hi = np.zeros((n, 3)), np.zeros((n, 3))
    ext = {d: (np.min([p.min(0) for p in v], 0), np.max([p.max(0) for p in v], 0)) for d, v in ph.items()}
    for i, x in enumerate(names):
        d, _, q = L[x]
        a, _ = axis(d)
        lo[i], hi[i] = np.array(q) + ext[tuple(d)][0], np.array(q) + ext[tuple(d)][1]
        lo[i, a], hi[i, a] = -np.inf, np.inf
    ax = np.array([axis(L[x][0])[0] for x in names])
    mod = np.array([-1 if module_of(x) is None else module_of(x) for x in names])
    idx = {x: i for i, x in enumerate(names)}
    killed = {frozenset((idx[k[0]], idx[k[2]])) for k in D['kill']}
    r = collections.Counter()
    best = {'平行': (np.inf,), '直角': (np.inf,)}
    close = []
    kill_max = -np.inf
    for i in range(n - 1):
        j = np.arange(i + 1, n)
        gap = np.maximum(lo[j] - hi[i], lo[i] - hi[j]).max(1)      # 座標の差。3 以上なら影響しない
        for jj, g in zip(j, gap):
            if frozenset((i, jj)) in killed:
                r['決めた衝突の組'] += 1
                kill_max = max(kill_max, g)
                continue
            if mod[i] >= 0 and mod[i] == mod[jj]:
                r['同じ部品の中の組'] += 1
                continue
            r['調べた組'] += 1
            t = '平行' if ax[i] == ax[jj] else '直角'
            if g < best[t][0]:
                best[t] = (float(g), names[i], names[jj])
            if g < 3:
                close.append([names[i], names[jj], float(g)])
    r = dict(r)
    r['宇宙船の通り道の横の広がり'] = [int(min(v[0][k] for d, v in ext.items() for k in range(3) if not d[k])),
                               int(max(v[1][k] for d, v in ext.items() for k in range(3) if not d[k]))]
    r['決めた衝突の組の間隔の最大'] = float(kill_max)
    r['最小の間隔'] = best
    r['3 マス未満の組'] = close
    # 1 本の列の上の、続く衝突の距離と、消される場所と消す場所の順番
    ev = collections.defaultdict(list)
    for a, k, b, pos, m in D['kill']:
        for u, v, role in ((a, b, '消す'), (b, a, '消される')):
            i, g = axis(L[u][0])
            ev[u].append((g * (L[v][2][i] - L[u][2][i]), role))
    md, wrong, cin, cout = np.inf, [], np.inf, np.inf
    for u, e in ev.items():
        e.sort()
        md = min([md] + [y[0] - x[0] for x, y in zip(e, e[1:])])
        vic = [p for p, o in e if o == '消される']; kil = [p for p, o in e if o == '消す']
        if vic and kil and max(vic) >= min(kil):
            wrong.append(u)
        if module_of(u) is not None:
            if vic: cin = min(cin, -max(vic))
            if kil: cout = min(cout, min(kil))
            if u[0] != 'T' and kil: wrong.append(u)
            if u[0] in 'KL': wrong.append(u)
    r['同じ列の上の続く衝突の最小の距離'] = md
    r['消される場所が消す場所より先にある列'] = wrong
    r['部品の決めた点から手前の衝突までの最小'] = cin
    r['部品の決めた点から先の衝突までの最小'] = cout
    return r


def check_module(D, spec):
    """部品の列の位置・時刻・型が、spec と同じか。カウンターどうしで 17 本の置き方が同じか。"""
    bad, rel = [], {}
    for r in D['regs']:
        q0, t0 = D['base'][str(r)]
        g = {}
        for x, (d, t, q) in D['L'].items():
            if module_of(x) == r:
                g[x.split('.')[0]] = [list(d), t - t0, [a - b for a, b in zip(q, q0)]]
        for i, ln in spec['counter']['inputs'].items():
            if g.get(i) != ln:
                bad.append([r, i, g.get(i), ln])
        rel[r] = g
    first = rel[D['regs'][0]]
    bad += [[r, 'ほかのカウンターと違う'] for r in rel if rel[r] != first]
    if D['pat'] != spec['counter']['pattern']:
        bad.append('型が違う')
    return {'カウンター': len(rel), '1 個の列の数': len(first), '食いちがい': bad}


# ---------------------------------------------------------------- 論理式（補題 6 の表）
def table(D):
    """補題 6 の表を、文章から組み立てる。{列: {(消す列, コマのずれ)}}。T* はカウンターを通ったあとの T。"""
    prog, F = D['prog'], collections.defaultdict(set)
    ops = {'+': [], '-': []}
    test = collections.defaultdict(list)
    nsel = collections.defaultdict(set)
    for j, p in enumerate(prog):
        F[f'S{j}'].add((f'U{j}', 0))
        if p[0] == 'inc':
            nsel[p[1]].add((f'S{j}', 0)); F['NOP+'].add((f'S{j}', 0))
            if p[2] != 'H': F[f'U{p[2]}'].add((f'S{j}', 1))
        else:
            r = p[1]
            F[f'NT{r}'].add((f'S{j}', 0)); nsel[r].add((f'V{j}', 1)); F['NOP-'].add((f'V{j}', 1))
            F[f'V{j}'] |= {(f'U{j}', 0), (f'NQ{r}', 0)}
            F[f'Z{j}'] |= {(f'U{j}', 0), (f'T*.{r}', 0)}
            F[f'NQ{r}'].add((f'T*.{r}', 0))
            if p[2] != 'H': F[f'U{p[2]}'].add((f'Z{j}', 1))
            if p[3] != 'H': F[f'U{p[3]}'].add((f'V{j}', 2))
    F['U0'].add(('START', 0))
    for r in D['regs']:
        F[f'T.{r}'].add((f'NT{r}', 0))
        F[f'NT{r}']                                      # 判定する命令がなければ、消す列はない
        F[f'NQ{r}'].add((f'T*.{r}', 0))
        F[f'NSEL{r}'] = nsel[r]
    for l in INPUTS:
        for o in '+-':
            if D['pat'][o][l]:
                F[f'R{l}{o}'].add((f"R'{l}{o}", 1)); F[f"R'{l}{o}"].add((f'R{l}{o}', 0))
                F[f'D{l}{o}'] |= {(f"R'{l}{o}", 0), (f'NOP{o}', 0)}
                F[f'NC{l}'].add((f'D{l}{o}', 0))
        for r in D['regs']:
            F[f'X{l}.{r}'] |= {(f'NSEL{r}', 0), (f'NC{l}', 0)}
            F[f'{l}.{r}'].add((f'X{l}.{r}', 0))
    return {k: v for k, v in F.items()}


def contract(D):
    """中継（消す列が 1 本だけの、表に出ない列）をたどって消し、表の形の論理式にする。"""
    kil = collections.defaultdict(list)
    for a, _, b, _, m in D['kill']:
        kil[b].append((a, m))
    want = table(D)
    known = set(want) | {'START'}
    got, relay, problems = collections.defaultdict(set), collections.Counter(), []
    for b in known:
        for a, m in kil[b]:
            inv, seen = 0, set()
            while a not in known and a not in seen and len(kil[a]) == 1:
                seen.add(a); inv += 1
                a, m2 = kil[a][0]; m += m2
            if a not in known or inv % 2 or m % D['N']:
                problems.append([b, a, m, inv]); continue
            relay[inv] += 1
            got[b].add(((a.replace('T.', 'T*.') if a.startswith('T.') else a), m // D['N']))
    other = [x for x in D['L'] if x not in known and module_of(x) is None and len(kil[x]) != 1]
    diff = {b: [sorted(got[b]), sorted(want.get(b, ()))] for b in want if got[b] != want[b]}
    return {'表に出る列': len(want), '式の項': sum(map(len, got.values())),
            '中継の台数の分布': {str(k): v for k, v in sorted(relay.items())},
            '違う式': diff, 'たどれない': problems, '表にも中継にもない列': other}


# ---------------------------------------------------------------- 命令表の素直な解釈
def interpret(prog, regs, start, frames):
    """命令表をそのまま動かす。1 コマに 1 つ、判定で 0 でなければ 2 コマ使う（補題 6 の帰納法）。

    (コマごとの (命令, 種類, カウンター, 結果), ±1 の一覧, 止まったコマ, 終わりの数)。
    """
    c, j, f = dict(zip(regs, start)), 0, 0
    ins, ops, vals = {}, [], []
    halt = None
    while f < frames:
        if j == 'H':
            break
        p = prog[j]
        ins[f] = (j, p[0], p[1], c[p[1]])
        if p[0] == 'inc':
            ops.append((f, p[1], 1)); c[p[1]] += 1; nxt, w, out = p[2], 1, 'S'
        elif c[p[1]] == 0:
            nxt, w, out = p[2], 1, 'Z'
        else:
            if f + 1 < frames:
                ops.append((f + 1, p[1], -1)); c[p[1]] -= 1
            nxt, w, out = p[3], 2, 'V'
        if nxt == 'H':
            halt = (f, f'{out}{j}')
        j = nxt; f += w
    return ins, ops, halt, [c[r] for r in regs]


# ---------------------------------------------------------------- 枠ごとの計算
@njit(cache=True)
def _run(n0, n1, bq, dq, rl, q, typ, A, B, M, val, of, cp, N, nreg, frz, frame0, start_line, count, before,
         pp, pn, h0, oplog, tlog, err, base_n):
    """出来事を起きる時刻の順に処理する。

    出来事 e は、毎枠くりかえし、n 番目の 48 世代に枠 n - q[e] を扱う（並びは 48 世代の中の順）。
    typ 1: 列 A の枠 s が、いれば列 B の枠 s+M を消す
        3: 判定の列 A が、カウンター B の軸を横切る
        4: 入り口の列 A（カウンター B、入り口 M）が部品に入る（空きを書きとめる）
        5: カウンター B の操作の、最後の枠が高さ 0 を通り終える（枠 F から始まる型を探す）
    列の始まりと終わり（bq・dq）は、ほかの出来事に影響しないので、32 枠ずつまとめて、早め・遅めに行う。
    """
    nop = 0
    nq = len(q)
    HC = 1024
    hole = np.zeros((nreg, 5, HC), np.uint8)
    book = h0.copy()                      # 帳簿の数（高さ 0 を通り終えた操作を済ませた数）
    phys = h0.copy()                      # 静物の本当の高さ（反応の終わる時刻まで遅らせる）
    pend = np.zeros((nreg, 4096, 2), np.int64)
    ph0 = np.zeros(nreg, np.int64); ph1 = np.zeros(nreg, np.int64)
    for n in range(n0, n1):
        if n % 32 == 0:
            for e in range(len(bq)):          # 列の始まり：32〜63 枠先の宇宙船を置く
                a = e
                for s in range(n - bq[e] + 32, n - bq[e] + 64):
                    k = of[a] + (s & cp[a])
                    if a == start_line:
                        val[k] = 1 if 0 <= s < N else 0
                    elif rl[e, 1] >= 0 and s < frz[a]:      # 型の輪のはじめの中身
                        val[k] = 0
                        o = (s - 140) % N
                        if o > N // 2: o -= N
                        for i in range(pn[rl[e, 0], rl[e, 1]]):
                            if pp[rl[e, 0], rl[e, 1], i] == o:
                                val[k] = 1
                    else:
                        val[k] = 1
                for s in range(n - dq[e] - 32, n - dq[e]):  # 列の終わり：コマごとに数える
                    f = s // N - frame0
                    if 0 <= f < count.shape[1]:
                        count[a, f] += val[of[a] + (s & cp[a])]
        for e in range(nq):
            s = n - q[e]
            t = typ[e]
            a = A[e]
            if t == 1:
                if val[of[a] + (s & cp[a])]:
                    b = B[e]; sb = s + M[e]
                    if sb >= frz[b]:
                        val[of[b] + (sb & cp[b])] = 0
            elif t == 3:
                r = B[e]
                f = s // N - frame0
                # 途中の操作のうち、反応の終わったものを静物に反映する
                now = 48 * s + 64
                while ph0[r] < ph1[r]:
                    k = ph0[r] % 4096
                    if 48 * pend[r, k, 0] + 3336 + 20 * phys[r] + 18 > now: break
                    phys[r] += pend[r, k, 1]; ph0[r] += 1
                if val[of[a] + (s & cp[a])]:
                    if 0 <= f < count.shape[1]:
                        before[r, f] += 1
                    if (book[r] == 0) != (phys[r] == 0): err[0] += 1    # 帳簿と静物で判定が違う
                    if book[r] == 0: val[of[a] + (s & cp[a])] = 0
                    tlog[r] = s
            elif t == 4:
                r = B[e]
                if hole[r, M[e], s % HC] == 1 and s // N - frame0 >= base_n: err[1] += 1  # 1024 枠たっても型に入らない空き
                hole[r, M[e], s % HC] = 0 if val[of[a] + (s & cp[a])] else 1
            else:
                r = B[e]
                if s // N - frame0 < base_n: continue
                hit = 0
                for o in range(2):
                    ok = True
                    for l in range(5):
                        for i in range(pn[l, o]):
                            if hole[r, l, (s + pp[l, o, i]) % HC] != 1:
                                ok = False; break
                        if not ok: break
                    if ok:
                        hit += 1
                        for l in range(5):
                            for i in range(pn[l, o]):
                                hole[r, l, (s + pp[l, o, i]) % HC] = 2
                        sg = 1 - 2 * o
                        if sg < 0 and book[r] <= 0: err[2] += 1          # 数 0 で -1
                        if tlog[r] >= s: err[3] += 1                      # 判定と操作が重なった
                        book[r] += sg
                        pend[r, ph1[r] % 4096, 0] = s; pend[r, ph1[r] % 4096, 1] = sg; ph1[r] += 1
                        if nop < len(oplog):
                            oplog[nop, 0] = r; oplog[nop, 1] = s; oplog[nop, 2] = sg
                        nop += 1
    # 残った操作をすべて済ませた静物の高さ
    for r in range(nreg):
        while ph0[r] < ph1[r]:
            phys[r] += pend[r, ph0[r] % 4096, 1]; ph0[r] += 1
    return nop, book, phys


class Wiring:
    """配置から、時刻の順の出来事の表を作る。時刻と順番は、列の位置だけから決める。"""
    def __init__(self, D, kill=None):
        self.D, L = D, D['L']
        self.kill = kill = D['kill'] if kill is None else kill
        self.names = [x for x in L if module_of(x) is None or x[0] in 'TAW']
        self.id = {x: i for i, x in enumerate(self.names)}
        self.ri = {r: i for i, r in enumerate(D['regs'])}
        ev, at = [], collections.defaultdict(list)      # ev: (時刻, 種類, A, B, M)
        for a, _, b, _, m in kill:
            ta, tb = cross_times(L[a], L[b])
            t = ta                                       # 消す側の枠 0 が交わる所を通る時刻
            ev.append((t, 1, self.id[a], self.id[b], m))
            at[a].append(t); at[b].append(t - SLOT * m)
        for x in self.names:
            r = module_of(x)
            if r is None: continue
            t0 = D['base'][str(r)][1]
            h = x.split('.')[0]
            if h == 'T':
                t = t0 + 64                              # 軸まで 48 マス
                ev.append((t, 3, self.id[x], self.ri[r], 0))
                # 操作：枠 F〜F+69.5 が高さ 0 を通る。通り終えるのは 48(F+70)
                ev.append((t0 + SLOT * 70, 5, 0, self.ri[r], 0))
            else:
                t = L[x][1]                              # 部品の決めた点
                ev.append((t, 4, self.id[x], self.ri[r], INPUTS.index(h)))
            at[x].append(t)
        span, ends = [], []
        for x in self.names:
            assert at[x], f'どこともつながらない列 {x}'
            y = re.fullmatch(r"R(A0|A1|W0|W1|W2)([+-])", x)
            i, o = (INPUTS.index(y.group(1)), '+-'.index(y.group(2))) if y else (0, -1)
            ends.append((math.floor((min(at[x]) - 40) / SLOT), math.ceil((max(at[x]) + 40) / SLOT), i, o))
            # 1 本の列の上に同時にいる枠の数より大きい 2 のべきだけ、枠の値を覚える
            span.append(1 << int((max(at[x]) - min(at[x]) + 80) / SLOT + 136).bit_length())
        ends = np.array(ends, np.int64)
        self.bq, self.dq, self.rl = ends[:, 0].copy(), ends[:, 1].copy(), ends[:, 2:].copy()
        self.cp = np.array(span, np.int64) - 1
        self.of = np.concatenate([[0], np.cumsum(span)]).astype(np.int64)
        assert all(abs(e[4]) < 3 * D['N'] or e[1] != 1 for e in ev)
        ev.sort(key=lambda e: (e[0] % SLOT, e[0]))
        self.q = np.array([math.floor(e[0] / SLOT) for e in ev], np.int64)
        self.typ, self.A, self.B, self.M = (np.array([e[k] for e in ev], np.int64) for k in range(1, 5))
        self.pn = np.array([[len(D['pat'][o][l]) for o in '+-'] for l in INPUTS], np.int64)
        self.pp = np.zeros((5, 2, 32), np.int64)
        for i, l in enumerate(INPUTS):
            for k, o in enumerate('+-'):
                self.pp[i, k, :self.pn[i, k]] = D['pat'][o][l]

    def run(self, start, frames):
        """START のコマを 0 とし、コマ -QUIET から frames まで動かす。"""
        N = self.D['N']
        n = len(self.names)
        frz = np.full(n, -10 ** 15, np.int64)
        for x, i in self.id.items():                     # コマ LIVE より前は静かな値。そのあとは配線だけで動く
            if re.fullmatch(r"R(A0|A1|W0|W1|W2)[+-]|U\d+", x): frz[i] = LIVE * N
        count = np.zeros((n, frames + QUIET), np.int64)
        before = np.zeros((len(self.ri), frames + QUIET), np.int64)
        oplog = np.zeros((4 * frames + 100, 3), np.int64)
        err = np.zeros(4, np.int64)
        lo = int(self.bq.min()) - QUIET * N - 100
        hi = int(self.dq.max()) + frames * N + 100
        nop, book, phys = _run(lo, hi, self.bq, self.dq, self.rl, self.q, self.typ, self.A, self.B, self.M, np.zeros(self.of[-1], np.uint8), self.of, self.cp, N,
                               len(self.ri), frz, -QUIET, self.id['START'], count, before,
                               self.pp, self.pn, np.array(start, np.int64), oplog,
                               np.full(len(self.ri), -10 ** 15, np.int64), err, QUIET - 2)
        assert nop <= len(oplog)
        self.events = len(self.q) * (hi - lo)
        return dict(count=count, before=before, ops=oplog[:nop], nop=nop, book=book, phys=phys, err=err)


def compare(W, start, frames):
    """枠ごとの計算を、命令表の解釈と、コマごとに全部比べる。食いちがいの一覧を返す。"""
    D, N = W.D, W.D['N']
    prog, regs = D['prog'], D['regs']
    R = W.run(start, frames)
    ins, ops, halt, final = interpret(prog, regs, start, frames)
    cnt = lambda x, f: int(R['count'][W.id[x], f + QUIET])
    bad = []
    for k, what in enumerate(('帳簿の数と静物の高さで判定が違う', '型に合わない空き', '数 0 で -1', '判定と操作が重なる')):
        if R['err'][k]: bad.append([what, int(R['err'][k])])
    got = sorted((int(s) // N, regs[int(r)], int(g), int(s) % N) for r, s, g in R['ops'])
    # 列によって計算の終わる時刻が違うので、範囲のすぐ先のコマの操作が済んでいることがある。それも解釈と比べる
    ops = sorted(interpret(prog, regs, start, frames + 5)[1])
    must = sum(o[0] < frames for o in ops)
    if [g[:3] for g in got] != ops[:len(got)] or len(got) < must: bad.append(['±1 の並び', got[:6], ops[:6]])
    final = [c + sum(o[2] for o in ops[:len(got)] if o[1] == x) for c, x in zip(start, regs)]
    if any(g[3] != PAT0 for g in got): bad.append(['操作の始まる枠', sorted({g[3] for g in got})])
    dec = {j for j, p in enumerate(prog) if p[0] == 'dec'}
    for f in range(-2, frames):
        j, op, r, c = ins.get(f, (None, None, None, None))
        want = {}
        for i in range(len(prog)):
            want[f'U{i}'] = 0 if i == j else N
            want[f'S{i}'] = N if i == j else 0
            if i in dec:
                want[f'V{i}'] = N if i == j and c else 0
                want[f'Z{i}'] = N if i == j and not c else 0
        for x in regs:
            t = op == 'dec' and x == r
            want[f'T.{x}'] = N if t and c else 0
            want[f'NT{x}'] = 0 if t else N
            if f'NQ{x}' in W.id: want[f'NQ{x}'] = 0 if t and c else N
            b = int(R['before'][W.ri[x], f + QUIET])
            if b != (N if t else 0): bad.append(['判定の宇宙船の数', f, x, b])
        for x, v in want.items():
            if x in W.id and cnt(x, f) != v:
                bad.append(['列の値', f, x, cnt(x, f), v])
    # 止まる合図：行き先が H の列に、はじめて宇宙船が通るコマ
    sig = []
    for j, p in enumerate(prog):
        out = [('S', p[2])] if p[0] == 'inc' else [('Z', p[2]), ('V', p[3])]
        sig += [f'{o}{j}' for o, to in out if to == 'H']
    seen = [(f, x) for f in range(-2, frames) for x in sig if cnt(x, f)]
    if seen != ([halt] if halt else []): bad.append(['止まる合図', seen, halt])
    if list(R['book']) != final or list(R['phys']) != final:
        bad.append(['終わりの数', R['book'].tolist(), R['phys'].tolist(), final])
    return bad, dict(はじめ=list(start), 終わり=R['book'].tolist(), コマ=frames, 操作=R['nop'],
                     止まったコマ=halt[0] if halt else None, 出来事=W.events), ins


def frames_needed(D, start, cap=10 ** 6):
    ins, _, halt, _ = interpret(D['prog'], D['regs'], start, cap)
    return halt[0] + 4


def run_all(W, starts, tag, log):
    res, bad = [], []
    for s in starts:
        b, r, _ = compare(W, s, frames_needed(W.D, s))
        res.append(r)
        if b: bad.append([list(s), b[:5]])
    out = {'入力の数': len(res), '全部止まった': all(r['止まったコマ'] is not None for r in res),
           '操作の合計': sum(r['操作'] for r in res), 'コマの合計': sum(r['コマ'] for r in res),
           '処理した出来事': sum(r['出来事'] for r in res), '結果': [[r['はじめ'], r['終わり'], r['止まったコマ']] for r in res],
           '食いちがい': bad}
    log(f'  {tag}: 入力 {len(res)}、±1 {out["操作の合計"]} 回、食いちがい {len(bad)}')
    return out


def u22_inputs(D, k, frames, seed=2):
    """枝（+1、0 のとき、0 でないとき）をできるだけ多く通る入力を、解釈だけで選ぶ。"""
    rnd, seen, out = random.Random(seed), set(), []
    for _ in range(k):
        best = None
        for _ in range(4000):
            s = tuple(rnd.choice((0, 0, 1, 2, 3, 5, 8)) for _ in D['regs'])
            ins, _, _, _ = interpret(D['prog'], D['regs'], s, frames)
            br = {(j, op, op == 'dec' and c > 0) for j, op, r, c in ins.values()}
            if best is None or len(br - seen) > best[0]: best = (len(br - seen), s, br)
        out.append(best[1]); seen |= best[2]
    return out, seen


def mutants(D, start):
    """わざと壊した配線。枠ごとの計算か、位置の検査のどちらかで見つかるはず。"""
    W = Wiring(D); fr = frames_needed(D, start)
    rnd = random.Random(7)
    out, missed = 0, []
    for i in range(len(D['kill'])):
        for what in ('消す', '枠'):
            K = [list(x) for x in D['kill']]
            if what == '消す':
                gone = K.pop(i)                          # 衝突を 1 つなくす
                if sum(gone[0] in (x[0], x[2]) for x in K) == 0 or sum(gone[2] in (x[0], x[2]) for x in K) == 0: continue
            else:
                K[i][4] += rnd.choice((1, -1))           # 枠を 1 つずらす
            b, _, _ = compare(Wiring(D, K), start, fr)
            out += 1
            if b: continue
            # 答えの変わらない壊し方（重ねて効く配線など）は、位置だけの検査で見つかるか
            x, _, y, _, m = K[i] if what == '枠' else D['kill'][i]
            ta, tb = cross_times(D['L'][x], D['L'][y])
            if what == '枠':
                hit = m != math.ceil((ta - tb) / SLOT - 1e-9)            # 枠のずれが位置と合わない
            else:
                c = 3 - axis(D['L'][x][0])[0] - axis(D['L'][y][0])[0]
                hit = abs(D['L'][x][2][c] - D['L'][y][2][c]) < 12         # 決めていない衝突になる
            missed.append([what, D['kill'][i], hit])
    return {'壊した配線': out, '動きは変わらないもの': len(missed),
            'そのうち位置の検査で見つかるもの': sum(x[2] for x in missed), '一覧': missed}


# ---------------------------------------------------------------- 全部を動かす
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('search'); ap.add_argument('--out', default=None)
    ap.add_argument('--u22', type=int, default=6); ap.add_argument('--u22-frames', type=int, default=50)
    ap.add_argument('--no-mutants', action='store_true')
    a = ap.parse_args()
    t0 = time.time()
    log = lambda *x: print(f'[{time.time() - t0:6.0f}s]', *x, flush=True)
    runs = os.path.join(a.search, 'runs', 'logic_3-6-5_')
    spec = load(runs + 'spec.json.gz')
    ph, life = ship_phases(spec), Life(480)
    kinds = turned_kinds(spec, ph)
    files = {'move': 'move_layout', 'double': 'double_layout', 'addmachine': 'addmachine_layout',
             'addmachine_b': 'addmachine_layout_b', 'u22': 'u22_layout'}
    D = {k: load(runs + v + '.json.gz') for k, v in files.items()}
    res = {}
    for k, d in D.items():
        r = res[k] = {'N': d['N'], '列': len(d['L'])}
        r['衝突'] = check_crossings(d, kinds, ph, life)
        r['間隔'] = check_spacing(d, ph)
        r['部品'] = check_module(d, spec)
        if not k.startswith('add'):                      # 専用の配線は、表と作りが違う（文書のとおり）
            r['論理式'] = contract(d)
        log(k, json.dumps({x: (len(v['食いちがい']) if '食いちがい' in v else v.get('違う式')) for x, v in r.items() if isinstance(v, dict)}, ensure_ascii=False),
            '間隔', r['間隔']['最小の間隔'], '3 マス未満', len(r['間隔']['3 マス未満の組']))
    pairs = lambda n: [(x, y) for x in range(n) for y in range(n)]
    W = {k: Wiring(d) for k, d in D.items()}
    res['move']['動き'] = run_all(W['move'], pairs(7), 'move', log)
    res['double']['動き'] = run_all(W['double'], [(x, y) for x in range(7) for y in (0, 3)], 'double', log)
    for k in ('addmachine', 'addmachine_b'):
        res[k]['動き'] = run_all(W[k], pairs(7) + [(40, 5), (150, 0)], k, log)
    def save():
        if a.out:
            with open(a.out, 'w', encoding='utf-8') as f:
                json.dump(res, f, ensure_ascii=False, indent=1, default=lambda x: x.item() if hasattr(x, 'item') else list(x))

    save()
    if not a.no_mutants:
        res['壊した配線'] = {k: mutants(D[k], (2, 1)) for k in ('addmachine', 'move')}
        log('壊した配線', {k: (v['壊した配線'], v['動きは変わらないもの'], v['そのうち位置の検査で見つかるもの']) for k, v in res['壊した配線'].items()})
    save()
    if a.u22:
        ins, seen = u22_inputs(D['u22'], a.u22, a.u22_frames)
        out = []
        for s in ins:
            b, r, _ = compare(W['u22'], s, a.u22_frames)
            r['食いちがい'] = b[:10]; out.append(r)
            log('u22', s, '±1', r['操作'], '食いちがい', len(b))
        n = len(D['u22']['prog'])
        res['u22']['動き'] = {'結果': out, '通った枝': len(seen),
                            '枝の総数': sum(1 if p[0] == 'inc' else 2 for p in D['u22']['prog']), '命令の数': n}
    save()
    log('終わり')


if __name__ == '__main__':
    main()
