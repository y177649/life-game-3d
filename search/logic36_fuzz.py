"""3,6/5：配線プログラム（logic36_compile.py）と、その検査（logic36_layout_proof.py の check、logic36_logic.py の netlist）の無作為試験。
A. compile：小さなカウンター機械を無作為に作り、配線 → check・netlist → 論理の計算（simulate）を、命令表をじかに読む計算（direct）と、±1 の行われるコマまで比べる。
B. mutate：合格した配置を 1 か所だけ（または、記録もそろえて）変え、check と netlist が合格のままのものについて、本当に正しいかを調べる。
正しいかどうかは、配置に書いてある衝突の一覧（kill）を使わない計算で決める：
  crossings：列の位置と時刻だけから、近づく列の組を全部さがし、どちらがどの枠を消すかを求める（衝突の種類の表 K.table を使う）
  Values   ：その衝突だけから、列の値を定義どおり（補題 7 の「枠の式」）に再帰で計算する。simulate とは別の書き方
  physical ：衝突 1 か所を、セルの世代計算でじかに動かし、消える枠が記録と同じかを見る（種類の表も使わない）
A の配線の制限時間は、ほかの仕事で混んでいても結果が変わりにくいよう、実時間でなく CPU 時間で測る（配線の手順は変えない）。
check は 1 回 4 秒のうちほとんどが、配置によらない準備（部品の計算など）なので、準備だけを使い回す（plain_check で、使い回さない場合との一致も見る）。
usage: python -X utf8 logic36_fuzz.py [compile|mutate|all] 出力先 [A の CPU 秒] [B の CPU 秒] [種]     （search/ で動かす。mutate は、出力先に前の結果があれば、それに足す。結果は 出力先/result.json）"""
import collections
import copy
import functools
import gzip
import json
import os
import sys
import time
import types

import numpy as np

import logic36_compile as C
import logic36_kinds as K
import logic36_layout_proof as LP
import logic36_logic as LG
import logic36_r110 as R
from logic36 import GP, P, run
from logic36_circuit import SH, V

DIR = "runs/logic36_parts"; INS = ("A0", "A1", "W0", "W1", "W2"); CPU = time.process_time
RAW = (LP.module, LP.splash, K.table)                                       # 使い回さない、元の関数


def setup():
    """準備の計算（配置によらない）を 1 回だけにする"""
    R.init(DIR); C.only_checked(); LP.module = functools.lru_cache(None)(RAW[0]); LP.splash = functools.lru_cache(None)(RAW[1]); tab = {}
    K.table = lambda kinds: tab.setdefault(len(kinds), None) or tab.__setitem__(len(kinds), RAW[2](kinds)) or tab[len(kinds)]
    C.time = types.SimpleNamespace(time=CPU)                                # 配線の制限時間を CPU 時間で測る


def plain_check(D):
    """元のままの check（準備を使い回さない）"""
    keep = LP.module, LP.splash, K.table; LP.module, LP.splash, K.table = RAW
    try:
        return LP.check(DIR, D)[0]
    finally:
        LP.module, LP.splash, K.table = keep


def direct(prog, start, F):
    """命令表をじかに読む計算。start は {カウンター: 数}。戻り値：([(コマ, カウンター, 操作)], 終わりの数, 止まる命令の (コマ, 列の名前) か None)"""
    c, j, f, ops = dict(start), 0, 0, []
    while f < F:
        i = prog[j]; r = i[1]
        if i[0] == "inc":
            ops.append((f, r, "+")); c[r] += 1; n, w, col = i[2], 1, f"S{j}"
        elif c[r] == 0:
            n, w, col = i[2], 1, f"Z{j}"
        else:
            if f + 1 < F:
                ops.append((f + 1, r, "-")); c[r] -= 1
            n, w, col = i[3], 2, f"V{j}"
        if n == "H":
            return ops, c, (f, col)
        j, f = n, f + w
    return ops, c, None


def direct_states(prog, start, F):
    """命令表をじかに読んだときの、宇宙船が通るはずの列：{(コマ, S・V・Z の列の名前)}。止まった合図も含む（V・Z は命令の始まるコマ）"""
    c, j, f, o = dict(start), 0, 0, set()
    while f < F and j != "H":
        i = prog[j]; r = i[1]; o.add((f, f"S{j}"))
        if i[0] == "inc":
            c[r] += 1; j, f = i[2], f + 1
        elif c[r] == 0:
            o.add((f, f"Z{j}")); j, f = i[2], f + 1
        else:
            c[r] -= 1; o.add((f, f"V{j}")); j, f = i[3], f + 2
    return o


# ---------------------------------------------------------------- 位置だけからの計算
def crossings(D):
    """列の位置と時刻だけから、近づく列の組を全部さがす。戻り値：([(消す列, 場所, 消される列, 場所, 枠のずれ)], 決まりの外の近づき方)"""
    kinds = json.load(open(K.OUT)); T = K.table(kinds["kinds"]); L = D["L"]; nm = list(L); ax = np.array([R.ax(L[n][0]) for n in nm]); q = np.array([np.asarray(L[n][2], np.int64) for n in nm]); out, odd = [], []
    cnt = lambda n: n.split(".")[1] if "." in n and (n.split(".")[0] in INS + ("T",) or n[0] in "LK") else None
    for i in range(len(nm)):
        near = np.abs(q - q[i]) <= 11; near[:, ax[i]] = True; near[np.arange(len(nm)), ax] = True      # 通り道は -2〜+7 なので、差が 11 以下だと 3 マス離れない
        for j in np.flatnonzero(near.all(1)):
            a, b = nm[i], nm[j]
            if j <= i or cnt(a) is not None and cnt(a) == cnt(b):
                continue
            hit = []
            for x, y in ((a, b), (b, a)):
                A, B = L[x], L[y]; da, db = tuple(int(v) for v in A[0]), tuple(int(v) for v in B[0]); r = T.get((da, db), {}).get(K.norm(da, A[1], A[2], db, B[1], B[2]))
                if r and kinds["result"][str(r[0])][0]:
                    (_, t0, q0), (_, t1, q1) = K.lines_of(kinds["kinds"][r[0]], r[1]); m = (K.raw(da, t0, q0, db, t1, q1)[0] - K.raw(da, A[1], A[2], db, B[1], B[2])[0]) // GP
                    at = lambda l, p: (int(p[R.ax(l[0])]) - int(l[2][R.ax(l[0])])) * int(np.sum(l[0])) / 15; hit.append((x, at(A, B[2]), y, at(B, A[2]), m))
            if len(hit) == 1:
                out.append(hit[0])
            else:
                odd.append((a, b, len(hit)))
    return out, odd


class Values:
    """crossings の一覧だけから、列の値を、補題 7 の「枠の式」のとおりに再帰で計算する（コマ f、コマの中の番号 φ ごと）。
    型に出る φ と、出ない φ の代表 1 つを持つ（枠のずれがコマの倍数なので、出ない φ はどれも同じ値になる）"""
    LOW = -4                                                                # これより前のコマは、静かな値

    def __init__(self, D, X, start):
        self.N, self.regs = D["N"], list(D["base"]); self.by = collections.defaultdict(list); self.memo, self.cn, self.start = {}, {}, start
        self.pat = LP.module(DIR)[3]; s = sorted({x for p in self.pat.values() for v in p.values() for x in v}); self.phi = s + [None]; self.on = lambda v: np.array([x in set(v) for x in self.phi])
        for a, ka, b, kb, m in X:
            if m % self.N:
                raise ValueError("枠のずれがコマの倍数でない")
            self.by[b].append((kb, a, ka, m // self.N))
        [v.sort() for v in self.by.values()]

    def value(self, n, k, f):
        """列 n の、場所 k の手前までの衝突を過ぎたあとの、コマ f の値"""
        e = [x for x in self.by[n] if x[0] < k]; test = n[:2] == "T." and k > 0; key = (n, len(e), test, f)
        if key not in self.memo:
            if n == "START":
                v = np.full(len(self.phi), f == 0)
            elif f <= self.LOW and n[0] == "R" and n[1] != "'" and e:
                v = self.on(self.pat[n[-1]][n[1:-1]])
            elif f <= self.LOW and n[0] == "U":
                v = np.ones(len(self.phi), bool)
            else:
                v = np.ones(len(self.phi), bool)
                for kb, a, ka, w in e:
                    v = v & ~self.value(a, ka, f - w)
            if test and self.count(int(n[2:]), f) == 0:
                v = np.zeros(len(self.phi), bool)
            self.memo[key] = v
        return self.memo[key]

    def op(self, r, f):
        g = [~self.value(f"{l}.{r}", 0, f) for l in INS]
        if not any(x.any() for x in g):
            return ""
        o = [s for s, p in self.pat.items() if all(np.array_equal(x, self.on(p[l])) for x, l in zip(g, INS))]
        if not o:
            raise ValueError(f"型と違う空き コマ {f} カウンター {r}")
        return o[0]

    def count(self, r, f):
        """コマ f - 1 までの操作を済ませた数"""
        if f <= self.LOW:
            return self.start[r]
        if (r, f) not in self.cn:
            o = self.op(r, f - 1); c = self.count(r, f - 1) + {"": 0, "+": 1, "-": -1}[o]
            if c < 0:
                raise ValueError("数が負")
            self.cn[r, f] = c
        return self.cn[r, f]

    def run(self, F):
        ops = []
        for f in range(self.LOW, F):
            for r in self.regs:
                t = self.value(f"T.{r}", 0, f); o = self.op(r, f)
                if t.any() != t.all() or o and t.any():
                    raise ValueError(f"判定がそろっていないか、±1 と重なる コマ {f} カウンター {r}")
                ops += [(f, r, o)] if o else []
        return ops, {r: self.count(r, F) for r in self.regs}


    def states(self, prog, F):
        """宇宙船の通った S・V・Z の列：{(コマ, 名前)}。コマの全部の枠でそろっていること"""
        o = set()
        for n in [f"S{j}" for j in range(len(prog))] + [f"{x}{j}" for j, i in enumerate(prog) if i[0] == "dec" for x in "VZ"]:
            for f in range(self.LOW, F):
                v = self.value(n, 10**9, f)
                if v.any() != v.all():
                    raise ValueError(f"状態の信号がそろっていない コマ {f} {n}")
                o |= {(f, n)} if v.all() else set()
        return o


def physical(D, x):
    """衝突 x = (消す列 a, _, 消される列 b, _, m) を、セルの世代計算で動かす。a の枠 0 だけを流し、b の枠 m-1, m, m+1 のうち m だけが消え、a が残れば True"""
    a, _, b, _, m = x; A, B = D["L"][a], D["L"][b]; k = LG.spot(D, a, b); t = int(A[1] + P * k); o = np.array(A[2]) + (int(round(k)) * 15) * V(*A[0])
    ship = lambda l, s, t: SH[tuple(int(v) for v in l[0])].at(t - int(l[1]) - GP * s) + np.asarray(l[2]) - o
    st = lambda S, t: np.concatenate([ship(A, 0, t)] + [ship(B, s, t) for s in S]); srt = lambda c: sorted(map(tuple, np.asarray(c).tolist()))
    return srt(run(st((m - 1, m, m + 1), t - 110), 300)) == srt(st((m - 1, m + 1), t + 190))


def ops_of(log):
    return sorted((x[0], x[1], x[2]) for x in log if x[2])


def judge(D, starts, F, X=None):
    """配置が、命令表 D["prog"] のとおりに動くか。戻り値：{"記録": 衝突の一覧が位置と合うか, "位置": 位置だけの計算, "simulate": …}（合えば "" 、違えば理由）"""
    r = {"記録": "", "位置": "", "simulate": "", "待ち時間": ""}; X, odd = X or crossings(D); rec = collections.Counter((k[0], k[2], int(k[4])) for k in D["kill"]); geo = collections.Counter((k[0], k[2], int(k[4])) for k in X)
    if odd or rec != geo:
        r["記録"] = f"決まりの外の近づき方 {odd[:2]} 記録だけ {list((rec - geo))[:2]} 位置だけ {list((geo - rec))[:2]}"
    for s in starts:
        s = {q: s[i % len(s)] for i, q in enumerate(sorted(D["base"]))}; w, c, h = direct(D["prog"], s, F); w = sorted(w)
        if not r["位置"]:
            try:
                val = Values(D, X, s); g, gc = val.run(F); r["位置"] = "" if sorted(g) == w and gc == c else f"はじめ {s}：{sorted(g)[:4]} {gc} / 命令表 {w[:4]} {c}"
                if not r["位置"] and not LG.netlist(D) and val.states(D["prog"], F) != direct_states(D["prog"], s, F):      # 専用の小さな配線には、状態の列がそろっていないので見ない
                    r["位置"] = f"はじめ {s}：±1 は同じだが、状態か止まった合図が違う"
            except (ValueError, KeyError, RecursionError) as e:
                r["位置"] = f"はじめ {s}：{type(e).__name__} {e}"
        if not r["simulate"]:
            try:
                e, log = LG.simulate(D, [s[q] for q in sorted(D["base"])], F); r["simulate"] = "" if ops_of(log) == w and e == [c[q] for q in sorted(D["base"])] else f"はじめ {s}：{ops_of(log)[:4]} {e} / 命令表 {w[:4]} {c}"
            except Exception as e:
                r["simulate"] = f"はじめ {s}：{type(e).__name__} {str(e)[:100]}"
        if h and not r["待ち時間"]:                                         # 答えの読み方：合図 + W より前に、すべての ±1 が高さ 0 を通るか
            try:
                f, n = h; t = D["L"][n][1] + P * max(LG.spot(D, n, k[0]) for k in D["kill"] if k[2] == n) + GP * D["N"] * f + LG.halt_wait(D); late = [o for o in w if D["base"][o[1]][1] + GP * (D["N"] * o[0] + 209.5) > t + 1]; r["待ち時間"] = f"{late[:3]}" if late else ""
            except (KeyError, ValueError) as e:
                r["待ち時間"] = f"{type(e).__name__} {e}"
    return r


def verdict(D, geometry=True):
    """(check の不合格, netlist の不合格)。例外は「例外」として数える"""
    def go(f):
        try:
            return [str(b[0]) if b[0] in KNOWN else "論理式" for b in f()]
        except Exception as e:
            return [f"例外 {type(e).__name__}"]
    return go(lambda: LP.check(DIR, D)[0]) if geometry else None, go(lambda: LG.netlist(D))


KNOWN = {"余分な項目", "整数でない値", "カウンターの番号", "命令表", "列のない衝突", "枠のずれがコマの倍数でない", "カウンターの中の列の衝突", "中継の元", "どこにもつながらない中継", "設計にない列", "ない列", "順番", "判定の前後", "入り口",
         "コマの枠数", "カウンターの一覧", "カウンターにない列", "列と列", "衝突の種類", "枠のずれ", "箱の場所", "型", "部品の列", "上の乱れと信号線", "箱と列", "箱と箱", "衝突の場所", "銃が置けない"}


# ---------------------------------------------------------------- A. 配線プログラム
FIXED = [("すぐ止まる（+1）", [("inc", 0, "H")]), ("すぐ止まる（判定）", [("dec", 0, "H", "H")]), ("自分へ戻る +1（止まらない）", [("inc", 0, 0), ("inc", 0, "H")]), ("自分へ戻る判定", [("dec", 0, "H", 0), ("inc", 0, "H")]),
         ("0 でも自分へ戻る（止まらない）", [("dec", 0, 0, 0), ("inc", 0, 0)]), ("行き先が両方同じ", [("dec", 0, 1, 1), ("inc", 1, "H")]), ("届かない命令", [("inc", 0, "H"), ("dec", 0, 0, 2), ("inc", 0, 1)]),
         ("止まる所が 3 つ", [("dec", 0, "H", 1), ("dec", 1, "H", 2), ("inc", 0, "H")]), ("+1 と -1 をくり返す（止まらない）", [("inc", 0, 1), ("dec", 0, "H", 0)]), ("使わない番号のあるカウンター", [("dec", 2, "H", 1), ("inc", 0, 0)]),
         ("カウンター 3 個", [("dec", 0, "H", 1), ("inc", 1, 2), ("inc", 2, 0)]), ("命令 6 個", [("dec", 0, 3, 1), ("inc", 1, 2), ("inc", 1, 0), ("dec", 1, "H", 4), ("inc", 0, 5), ("dec", 0, 3, 3)])]


def random_machine(rng):
    n, k = int(rng.choice([2, 3, 4, 5, 6], p=[.25, .25, .2, .15, .15])), int(rng.integers(1, 4)); to = lambda: "H" if rng.random() < .25 else int(rng.integers(n)); p = []
    for _ in range(n):
        r = int(rng.integers(k)); p.append(("inc", r, to()) if rng.random() < .5 else ("dec", r, *([to()] * 2 if rng.random() < .15 else [to(), to()])))
    u = sorted({i[1] for i in p}); return [(i[0], u.index(i[1]), *i[2:]) for i in p]


def features(p):
    """機械の特徴（届かない命令、止まらない、など）"""
    seen, st = set(), [0]
    while st:
        j = st.pop()
        if j != "H" and j not in seen:
            seen.add(j); st += p[j][2:]
    halts = sum(x == "H" for i in p for x in i[2:]); return [w for w, v in (("自己ループ", any(j in i[2:] for j, i in enumerate(p))), ("行き先が両方同じ", any(i[0] == "dec" and i[2] == i[3] for i in p)), ("届かない命令", len(seen) < len(p)),
            ("止まる所が 2 つ以上", halts > 1), ("止まれない", not any("H" in p[j][2:] for j in seen))) if v] + [f"命令 {len(p)}", f"カウンター {len({i[1] for i in p})}"]


def wire(prog, N, seed, sec, span=1500):
    """logic36_compile.py の __main__ と同じ手順。戻り値：(配置か None, つなげなかった所, 使った CPU 秒, 途中の配置)"""
    t0 = CPU(); net, todo = C.compile_(DIR, prog, N, seed, span); todo.sort(key=lambda x: (x[1][0] != "J", "." not in x[0], len(x) < 4, -net.L[x[0]][1])); bad = []
    for k, (a, b, adv, *_) in enumerate(todo):
        n, _, msg = net.connect(a, b, adv, t0 + sec)
        if n is None:
            bad.append((a, b, "時間切れ" if CPU() - t0 > sec else msg.split(" ")[0])); break       # 1 か所でもだめなら完成しないので、そこでやめる
        if CPU() - t0 > sec:
            bad += [(a, b, "時間切れ") for a, b, *_ in todo[k + 1:k + 2]]; break
    D = dict(L=net.L, kill=net.kill, ev=net.ev, N=N, prog=net.prog, base=net.base, pat=net.pat, regs=net.regs); return (None if bad else D), bad, CPU() - t0, D


def save(D, path):
    J = {**D, "L": {k: [[int(x) for x in l[0]], int(l[1]), [int(x) for x in l[2]]] for k, l in D["L"].items()}}; json.dump(J, gzip.open(path, "wt"), default=lambda x: x.tolist() if isinstance(x, np.ndarray) else int(x))


def part_a(out, budget, seed, note):
    rng = np.random.default_rng(seed); t0 = CPU(); res = []; note["A"] = res; F = 26; i = 0
    while CPU() - t0 < budget:
        name, prog = FIXED[i] if i < len(FIXED) else ("無作為", random_machine(rng)); N1 = [9600, 4800, 7200, 12000][i % 4]; k = len({q[1] for q in prog}); starts = [[0] * k, [1] * k, [2, 1, 3][:k], [0, 3, 1][:k]] + rng.integers(0, 5, (2, k)).tolist()
        for t in range(2):                                                  # だめなら、種を変え、N を 2 倍にしてもう 1 回だけ
            s, N = 1000 * seed + 10 * i + t, N1 * (t + 1); e = dict(番号=i, 種類=name, 命令表=prog, 特徴=features(prog), N=N, 種=s, 試み=t + 1); res.append(e)
            try:
                D, bad, sec, part = wire(prog, N, s, 30 + 5 * len(prog))
            except Exception as x:
                e.update(結果="配線できない", 理由=f"例外 {type(x).__name__} {str(x)[:60]}"); print(i, name, e["理由"], flush=True); continue
            e.update(配線秒=round(sec, 1), 列=len(part["L"]))
            if D is None:
                e.update(結果="配線できない", 理由=[list(b) for b in bad], 途中の配置を_netlist_が落とす=bool(verdict(part, False)[1])); print(i, name, len(prog), "命令", N, "配線できない", bad, round(sec), flush=True); continue
            c, n = verdict(D); t = CPU(); j = judge(D, starts, F); e.update(check=sorted(set(c)), netlist=sorted(set(n)), 計算=j, 計算秒=round(CPU() - t, 1)); path = f"{out}/fuzz_{i}_{s}.json.gz"; save(D, path); e["配置"] = path
            pick = np.random.default_rng(s).choice(len(D["kill"]), 6, replace=False); e["世代計算"] = [sum(physical(D, D["kill"][q]) for q in pick), 6]
            wrong = any(j.values()) or e["世代計算"][0] < 6; e["結果"] = ("★ 重大：検査に合格したのに違う" if wrong else "合格して正しい") if not c and not n else ("検査で不合格" + ("（動きも違う）" if wrong else "（論理は正しい）"))
            print(i, name, len(prog), "命令", N, "列", len(D["L"]), e["結果"], e["check"], e["netlist"], {a: b for a, b in j.items() if b}, e["世代計算"], round(sec), "秒", round(CPU() - t0), flush=True)
            if not c and not n:
                break
        dump(out, note); i += 1


# ---------------------------------------------------------------- B. 検査
def record(D):
    """衝突の一覧の場所・枠のずれを、いまの列の位置から書き直す。組が変わるか、決まりの外の近づき方があれば None"""
    X, odd = crossings(D)
    if odd or len(X) != len(D["kill"]) or {(x[0], x[2]) for x in X} != {(k[0], k[2]) for k in D["kill"]}:
        return None
    D["kill"] = [(a, int(round(ka)), b, int(round(kb)), int(m)) for a, ka, b, kb, m in X]; return D


def mutations(rng, D):
    """変え方の一覧：{名前: 関数（写しをその場で変え、何をしたかを返す）}"""
    L, kill, N = D["L"], D["kill"], D["N"]; nm = list(L); pick = lambda x: x[int(rng.integers(len(x)))]; relay = [n for n in nm if LG.RELAY(n)]; free = [n for n in nm if not C.part_of(n)]; ik = lambda: int(rng.integers(len(kill))); sg = lambda: int(rng.choice([-1, 1]))

    def shift(E, n, dt, dq):
        d, t, q = E["L"][n]; E["L"][n] = (d, int(t) + int(dt), np.asarray(q) + np.asarray(dq)); return f"{n} 時刻 {dt} 位置 {list(map(int, dq))}"

    def setk(E, i, **kw):
        k = dict(zip(("a", "ka", "b", "kb", "m"), E["kill"][i])); o = dict(k); k.update(kw); E["kill"][i] = tuple(k.values()); return f"{tuple(o.values())} → {tuple(k.values())}"
    axis = lambda: np.eye(3, dtype=int)[int(rng.integers(3))]

    def time_shift(E): return shift(E, pick(nm), sg() * pick([1, 2, 5, 20, 24, 48, 96, 240, 960, GP * N, int(rng.integers(1, 5000))]), [0, 0, 0])
    def space_shift(E): return shift(E, pick(nm), 0, axis() * sg() * pick([1, 2, 3, 8, 12, 15, 30, 60, 240, int(rng.integers(1, 3000))]))
    def along(E): n = pick(nm); k = sg() * int(rng.integers(1, pick([4, 40]))); return shift(E, n, 20 * k, 15 * k * V(*L[n][0]))                  # 同じ列の別の書き方
    def turn(E): n = pick(nm); d, t, q = L[n]; E["L"][n] = (tuple(-int(v) for v in d), t, q); return f"{n} 逆向き"
    def drop_kill(E): return f"{E['kill'].pop(ik())}"
    def drop_line(E): n = pick(nm); del E["L"][n]; return n
    def drop_both(E): n = pick(free); del E["L"][n]; E["kill"] = [k for k in E["kill"] if n not in (k[0], k[2])]; return n
    def dup(E): k = pick(kill); E["kill"].append(k); return f"{k}"
    def dup_shift(E): a, ka, b, kb, m = pick(kill); k = (a, ka + sg(), b, kb, m + sg() * N * int(rng.integers(2))); E["kill"].append(k); return f"{k}"
    def add_kill(E): k = (pick(nm), int(rng.integers(1, 300)), pick(nm), -int(rng.integers(1, 300)), N * int(rng.integers(3))); E["kill"].append(k); return f"{k}"
    def reverse(E): i = ik(); a, ka, b, kb, m = kill[i]; E["kill"][i] = (b, kb, a, ka, -m); return f"{kill[i]}"
    def swap_target(E):
        i, j = ik(), ik(); a, b = kill[i], kill[j]; E["kill"][i], E["kill"][j] = (*a[:2], *b[2:4], a[4]), (*b[:2], *a[2:4], b[4]); return f"{a} ⇔ {b}"
    def swap_names(E): a, b = pick(nm), pick(nm); E["L"][a], E["L"][b] = L[b], L[a]; return f"列 {a} ⇔ {b}"
    def rename(E):                                                          # 列 2 本の名前を、衝突の一覧の中でも入れかえる
        g = free if rng.random() < .3 else [n for n in free if not LG.RELAY(n)]; a, b = pick(g), pick(g); t = {a: b, b: a}; E["L"] = {t.get(n, n): l for n, l in L.items()}; E["kill"] = [(t.get(k[0], k[0]), k[1], t.get(k[2], k[2]), *k[3:]) for k in kill]; return f"名前 {a} ⇔ {b}"
    def place1(E): i = ik(); w = pick(["ka", "kb"]); return setk(E, i, **{w: kill[i][1 if w == "ka" else 3] + sg() * int(rng.integers(1, 4))})
    def place2(E): i = ik(); w = pick(["ka", "kb"]); return setk(E, i, **{w: kill[i][1 if w == "ka" else 3] + sg() * int(rng.integers(5, 200))})
    def slot(E): i = ik(); return setk(E, i, m=kill[i][4] + sg() * pick([1, 2, 5, N]))
    def pattern(E):
        o = pick(list(E["pat"])); l = pick([x for x in E["pat"][o] if E["pat"][o][x]]); v = E["pat"][o][l] = list(E["pat"][o][l]); i = int(rng.integers(len(v))); w = pick(["ずらす", "消す", "足す", "二重", "並べかえ"])
        if w == "ずらす": v[i] += sg() * int(rng.integers(1, 4))
        elif w == "消す": v.pop(i)
        elif w == "足す": v.append(max(v) + 1)
        elif w == "二重": v.append(v[i])
        else: v.reverse()
        return f"{o} {l} {w} {i}"
    def prog(E):
        p = E["prog"] = [tuple(i) for i in E["prog"]]; j = int(rng.integers(len(p))); i = list(p[j]); w = pick(["行き先", "カウンター", "種類", "消す", "足す"]); to = lambda: pick(["H", *range(len(p))])
        if w == "行き先": k = int(rng.integers(2, len(i))); i[k] = pick([x for x in ["H", *range(len(p))] if x != i[k]]); p[j] = tuple(i)
        elif w == "カウンター": i[1] = pick([r for r in range(3) if r != i[1]]); p[j] = tuple(i)
        elif w == "種類": p[j] = ("dec", i[1], i[2], i[2]) if i[0] == "inc" else ("inc", i[1], i[3])
        elif w == "消す": p.pop(j)
        else: p.append(("inc", i[1], to()))
        return f"{w} {j} → {p}"
    def base(E): r = pick(list(E["base"])); q, t = E["base"][r]; s = rng.random() < .5; E["base"][r] = ([int(x) for x in np.asarray(q) + axis() * sg() * (0 if s else pick([1, 15, 32]))], int(t) + (sg() * pick([1, 20, 48]) if s else 0)); return f"{r} {q, t} → {E['base'][r]}"
    def base_all(E):                                                        # 配置全体を平行移動する（場所の表し方 ka・kb と枠のずれは変わらない）
        dq, dt = rng.integers(-500, 500, 3), int(rng.integers(-5000, 5000)); [shift(E, n, dt, dq) for n in nm]; E["base"] = {r: ([int(x) for x in np.asarray(q) + dq], int(t) + dt) for r, (q, t) in E["base"].items()}; return f"全体 {dt} {dq.tolist()}"
    def regs(E): w = pick(["逆順", "足す", "消す", "二重"]); g = list(E["regs"]); E["regs"] = {"逆順": g[::-1], "足す": g + [7], "消す": g[1:], "二重": g + g[:1]}[w]; return f"{w} {E['regs']}"
    def frame(E): E["N"] = pick([N + 1, N * 2, N // 2, N // 4, 399]); return f"N {E['N']}"
    def extra(E):                                                           # 新しい列を足す。名前は、中継・回路・部品のものから選ぶ
        n = pick(nm); d, t, q = L[n]; x = pick(["r9999_0", "g9999_0", "S9", "U9", "V0x", "K9_9.0", "T.7", "NQ7", "X"]); E["L"][x] = (d, int(t), np.asarray(q) + axis() * sg() * pick([0, 3, 40, 5000])); return f"{x}（{n} の写し）"
    def moved_record(E):                                                    # 列を動かし、記録もいまの位置に合わせる。組が変わらないものだけ
        for _ in range(60):
            n = pick(free); d, t, q = L[n]; e = V(*d); o = pick([x for x in np.eye(3, dtype=int) if not (x * e).any()]); w = int(rng.integers(3)); dt, dq = [(GP * sg() * int(rng.integers(1, 6)), 0 * e), (sg() * int(rng.integers(1, 960)), 0 * e), (0, o * sg() * int(rng.integers(1, 12)))][w]; s = shift(E, n, dt, dq)
            if record(E): return s + "（記録も直す）"
            E["L"][n] = L[n]; E["kill"] = list(kill)
        return None
    def later(E):                                                           # 列 1 本を 1 コマ遅らせ、記録も合わせる（中継なら、動きは変わらない）
        n = pick(relay if rng.random() < .7 else free); s = sg(); shift(E, n, s * GP * N, [0, 0, 0]); return f"{n} を {s} コマ" if record(E) else None
    def order(E): E["kill"] = [kill[i] for i in rng.permutation(len(kill))]; E["L"] = {nm[i]: L[nm[i]] for i in rng.permutation(len(nm))}; return "並べかえ"
    def event(E): n = pick(nm); E["ev"][n] = [0, 1]; return n
    return dict(列を時刻だけずらす=time_shift, 列を位置だけずらす=space_shift, 同じ列の別の書き方=along, 列を逆向きに=turn, 衝突を消す=drop_kill, 列だけ消す=drop_line, 列と衝突を消す=drop_both, 衝突を二重に=dup, 衝突を少し変えて足す=dup_shift, 衝突を足す=add_kill, 消す側と消される側を逆に=reverse,
                衝突の相手を入れかえ=swap_target, 列の位置を入れかえ=swap_names, 名前を入れかえ=rename, 衝突の場所を1から3=place1, 衝突の場所を5以上=place2, 枠のずれ=slot, 型=pattern, 命令表=prog, 置き場所の記録だけ=base, 配置全体を動かす=base_all, カウンターの一覧=regs, コマの枠数=frame, 列を足す=extra,
                列と記録=moved_record, 列1本を1コマと記録=later, 並べかえ=order, evの記録=event)


def clone(D):
    return {**D, "L": dict(D["L"]), "kill": list(D["kill"]), "base": {r: (list(q), t) for r, (q, t) in D["base"].items()}, "pat": {o: dict(p) for o, p in D["pat"].items()}, "prog": list(D["prog"]), "regs": list(D["regs"]), **({"ev": dict(D["ev"])} if "ev" in D else {"ev": {}})}


def part_b(out, budget, seed, note, extra=()):
    LAY = {"move": "move_layout", "double": "double_layout", "addmachine": "addmachine_layout", "addmachine_b": "addmachine_layout_b"}; Ds = {n: LG.read_layout(f"runs/logic_3-6-5_{f}.json.gz") for n, f in LAY.items()}; Ds.update({f"配線 {os.path.basename(p)}": LG.read_layout(p) for p in extra})
    rng = np.random.default_rng(seed + 77); t0 = CPU(); tab = note["B"] = {k: collections.Counter(v) for k, v in note.get("B", {}).items()}; acc = note.setdefault("B_合格のまま", []); F = 16; starts = [[2, 1, 1], [0, 2, 1], [1, 0, 3]]; note["B_もとの配置"] = {}; sample = note["B_不合格の見本"] = collections.Counter(note.get("B_不合格の見本", {})); plain = note["B_準備を使い回さないcheckとの一致"] = note.get("B_準備を使い回さないcheckとの一致", [0, 0])
    for n, D in Ds.items():
        c, l = verdict(D); j = judge(D, starts, F); ph = [physical(D, k) for k in D["kill"][::8]]; note["B_もとの配置"][n] = dict(check=c, netlist=len(l), 計算={a: b for a, b in j.items() if b}, 世代計算=[sum(ph), len(ph)]); print(n, note["B_もとの配置"][n], flush=True)
    names = list(mutations(rng, Ds["move"])); i = 0; w = list(Ds)
    while CPU() - t0 < budget:
        n = w[(i // len(names) + i) % len(w)]; D = Ds[n]; op = names[i % len(names)]; i += 1; E = clone(D); what = mutations(rng, E if False else D)[op](E); add = n.startswith("add"); row = tab.setdefault(op, collections.Counter())
        if what is None:
            row["作れない"] += 1; continue
        row["試した"] += 1; l = verdict(E, False)[1] if not add else []      # 専用の小さな配線は、論理式の検査の対象ではない（PROOF_TURING.md の補題 6）
        c = verdict(E)[0] if not l or i % 5 == 0 else None                  # netlist で落ちたものは、5 つに 1 つだけ check も見る
        if c is not None and i % 97 == 0 and not any("例外" in x for x in c):
            plain[1] += 1; plain[0] += collections.Counter(str(b[0]) for b in plain_check(E)) == collections.Counter(c)
        if l or c:
            row["不合格：" + ("例外" if all("例外" in x for x in (l or []) + (c or [])) else "netlist" if l and c is None else "両方" if l and c else "netlist だけ" if l else "check だけ" if not add else "check（専用配線）")] += 1
            for x in sorted(set((l or []) + (c or []))): note["B_不合格の理由"][x] += 1
            if i % 9 == 0:                                                  # 落ちたものの見本：この試験の計算が、まちがいを本当に見つけられるか
                try:
                    j = judge(E, starts, F); g = "記録が位置と違う" if j["記録"] else "記録は合うが動きが違う" if j["位置"] else "正しいのに不合格"
                except Exception as x:
                    g = f"計算できない（{type(x).__name__}）"
                sample[g] += 1; sample["（内訳）" + op + "：" + g] += 1
            continue
        j = judge(E, starts, F); bad = {a: b for a, b in j.items() if b}; g = "正しい" if not bad else "論理が違う（専用配線は netlist の対象外）" if add and j["simulate"] and not j["記録"] else "★ 正しくない" if j["位置"] or j["記録"] or j["待ち時間"] else "位置は正しいが simulate だけ違う"
        row["合格のまま：" + g] += 1; acc.append(dict(配置=n, 変え方=op, 内容=what, 判定=g, 違い=bad))
        if bad: print(i, n, op, what, g, bad, flush=True)
        if i % 50 == 0: dump(out, note)
    note["B_数"] = sum(v["試した"] for v in tab.values()); dump(out, note)


def dump(out, note):
    json.dump(note, open(f"{out}/result.json", "w", encoding="utf8"), ensure_ascii=False, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x))


if __name__ == "__main__":
    mode, out = sys.argv[1], sys.argv[2]; ta, tb, seed = (int(v) for v in (sys.argv[3:] + ["1500", "900", "1"][len(sys.argv) - 3:])[:3]); os.makedirs(out, exist_ok=True); sys.setrecursionlimit(20000); setup()
    f = f"{out}/result.json"; note = json.load(open(f, encoding="utf8")) if os.path.exists(f) and mode == "mutate" else {}; note["B_不合格の理由"] = collections.Counter(note.get("B_不合格の理由", {})); note.setdefault("設定", {}).update({f"{mode} 種 {seed}": [ta, tb]})
    if mode in ("compile", "all"):
        part_a(out, ta, seed, note)
    if mode in ("mutate", "all"):
        good = [e["配置"] for e in note.get("A", []) if e.get("結果") == "合格して正しい"]; part_b(out, tb, seed, note, good[1:4])
    note["CPU秒"] = note.get("CPU秒", 0) + round(CPU()); dump(out, note); print("終わり", round(CPU()), "CPU 秒", flush=True)
