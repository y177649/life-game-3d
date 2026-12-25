"""3,6/5：カウンター機械の命令表から、銃の列（信号線）の置き方を作る。
命令：("inc", r, a) = カウンター r を +1 して a へ。("dec", r, a, b) = r が 0 なら a へ、そうでなければ -1 して b へ。"H" = 止まる
どの列も 1 コマ N 枠。列の枠 s = o + N f + φ（0 <= φ < N）が、コマ f の φ 番目を表す。状態の信号は φ によらず同じ値。
  U_j = ¬状態 j（次の状態を決める信号に消される）    S_j = ¬U_j
  dec：S_j が NT_r を消す → T_r（0 の判定の列）が通る → カウンターを過ぎた T_r は「0 でない」のときだけ残る
       V_j = S_j ∧ 0 でない（1 コマあとに -1、2 コマあとに b）    Z_j = S_j ∧ 0（1 コマあとに a）
  型の輪 R（1 周 N 枠）と PLUS / MINUS から C_l（今の命令で入り口 l のどの枠を空けるか）、X_{l,r} = C_l ∧ 選ばれた r が、入り口の列を消す
列の上の場所は 15 マス単位。どの列も、消される場所は負、ほかの列を消す（読む）場所は正にする。
usage: python -X utf8 logic36_compile.py DIR 機械の名前 N 種 秒 [範囲]"""
import itertools
import json
import os
import pickle
import sys
import time

import numpy as np

import logic36_module3 as M
import logic36_r110 as R
from logic36 import GP, P
from logic36_circuit import DD, V, after, before
from logic36_zero import tests

GAP = 11; OPW = 140                                                         # 宇宙船の列どうしの間隔の下限、コマの中で ±1 を始める枠
MACHINES = {"move": [("dec", 0, "H", 1), ("inc", 1, 0)],                    # r0 を r1 へ移す
            "double": [("dec", 0, "H", 1), ("inc", 1, 2), ("inc", 1, 0)],
            "dechalt": [("dec", 0, 1, "H"), ("inc", 1, "H")]}               # r0 が 0 でなければ、-1 して止まる（止まった合図のあとに -1 が来る場合）。0 なら r1 を +1 して止まる
# Korec の万能レジスター機械 U22（arXiv:1312.4414 と 1009.2706 の表）。(番号, レジスター, 行き先) は +1、(番号, レジスター, 引けたとき, 0 のとき) は -1。
# どちらの論文の表も q27 の 0 のときが q1 だが、それだと答えの R0 を増やす唯一の命令 q29 に行けない。q29 の誤植。Korec 1996 の原文（図 1、表 3、表 4）では q29 なので直した
U22 = """1 1 3 6;3 7 1;4 5 6 7;6 6 4;7 6 9 4;9 5 10;10 7 12 13;12 1 7;13 6 33 1;33 6 14;14 4 1 16;16 5 18 23;18 5 20 27;20 5 22 30;22 4 16;23 2 32 25;25 0 1 32;27 3 32 29;29 0 1;30 2 31;31 3 32;32 4 1 H"""


def _u22():
    r = [x.split() for x in U22.split(";")]; ix = {x[0]: i for i, x in enumerate(r)} | {"H": "H"}
    return [("inc", int(x[1]), ix[x[2]]) if len(x) == 3 else ("dec", int(x[1]), ix[x[3]], ix[x[2]]) for x in r]


MACHINES["u22"] = _u22()


IT = 8                                                                      # 0 の判定の当て方の番号。0 番は、判定の列が信号線 W1 と 5 マスしか離れず、W1 が流れていると数 1 以上でも消える


def module(o, rec=1, it=IT):
    """カウンター 1 個の列。戻り値：L、入り口 {名前: 列}、銃だけの列、操作ごとの空ける枠 {操作: {名前: 枠の一覧}}"""
    D, lib = M.setup(o); L = M.load(D, lib, json.load(open("runs/logic_3-6-5_module3.json"))[rec]); low = min(L.k.values()); B = np.array(D[0]["block"], np.int64)
    G = M.module_gates(); d, q = tests()[it]; inp = {"T": (d, 0, q + B.min(0)), "A0": G[0], "A1": G[1]}
    for g, j in zip(range(3), (6, 6, 9)):
        t, q = M.out_wire(L, g, j); inp[f"W{g}"] = (M.NZ, int(t), q)
    own = {f"L{l}": (M.Z, int(L.lane[l][0]), L.lane[l][1]) for l in (0, 1)}; own.update({f"K{l}_{v}": (d, int(t), q) for (l, v), (d, t, q) in L.X.items()}); pat = {}
    for op, nm in ((1, "+"), (-1, "-")):
        A, _ = L.ships((op,), 0, 160, 144); pat[nm] = {f"A{l}": sorted({s for s, _ in A[l]}) for l in (0, 1)} | {f"W{g}": sorted(L.gaps(A, g)) for g in range(3)}
    return L, inp, own, pat


def part_of(n):
    """カウンターの部品の列（入り口 6 本と、中の銃の列）か"""
    return n.split(".")[0] in ("T", "A0", "A1", "W0", "W1", "W2") or n[0] in "LK"


def only_checked(path="runs/logic_3-6-5_kinds.json"):
    """logic36_kinds.py で不合格だった衝突の種類を、配線に使わないようにする"""
    if os.path.exists(path):
        d = json.load(open(path)); ng = {json.dumps(d["kinds"][int(i)]) for i, v in d["result"].items() if not v[0]}; R.TYPES = [r for r in R.TYPES if json.dumps(list(r)) not in ng]; R.CACHE.clear(); R.RES.clear()


class Net:
    def __init__(self, N, rng):
        self.N, self.rng, self.L, self.o, self.kill, self.ev = N, rng, {}, {}, [], {}; self.nb = {}

    def arrays(self):
        nm = list(self.L); return nm, np.array([R.ax(self.L[n][0]) for n in nm], int), np.array([self.L[n][2] for n in nm], np.int64).reshape(-1, 3), np.array([part_of(n) for n in nm], bool)

    def free(self, new, kl):
        """new の列（名前 → 列）を置いてよいか。決めた衝突 kl の相手のほかは、どの列とも、2 本に直角な軸の座標が 12 以上違うこと（どれも無限に長い列とみなす）。
        平行な列とは 2 つの軸のどちらでも違うこと（こうすると、どの列からも、あとで直角に出る道がふさがらない）。
        例外：同じ列に同じ向きの軸でぶつかる列どうしは、その 1 つの軸だけ同じでよい。カウンターの部品の列とは、12 マス以上離れていればよい"""
        nm, A, Q, part = self.cache; it = list(new.items()); nb = {}
        for a, b in kl:
            nb.setdefault(a, set()).add(b); nb.setdefault(b, set()).add(a)
        ln = lambda n: new[n] if n in new else self.L[n]

        def bad(n, a, m, b, d, loose):
            if m in nb.get(n, ()):
                return False
            e = [c for c in range(3) if c != a and c != b]
            if a != b or loose:
                return all(d[c] for c in e)
            c = [c for c in e if d[c]]
            return len(c) == 2 or not any(R.ax(ln(p)[0]) != c[0] for p in nb.get(n, set()) & (nb.get(m, set()) | self.nb.get(m, set())))
        for i, (n, l) in enumerate(it):
            a = R.ax(l[0]); D = np.abs(Q - np.asarray(l[2])) <= GAP; mk = np.ones((len(nm), 3), bool); mk[:, a] = False; mk[np.arange(len(nm)), A] = False; c = np.flatnonzero((D & mk).any(1))
            if len(c) > 40 or any(bad(n, a, nm[j], A[j], D[j], part_of(n) or part[j]) for j in c):
                return False
            for n2, l2 in it[i + 1:]:
                b = R.ax(l2[0]); d = np.abs(np.asarray(l[2]) - np.asarray(l2[2])) <= GAP
                if any(d[c] for c in range(3) if c != a and c != b) and bad(n, a, n2, b, d, part_of(n) and part_of(n2)):
                    return False
        return True

    def put(self, nm, line, o=None):
        self.L[nm] = (line[0], int(line[1]), np.asarray(line[2])); self.ev.setdefault(nm, []); self.cache = self.arrays()
        if o is not None:
            self.o[nm] = o

    def spaced(self, nm, k):
        return all(abs(k - e) >= 5 for e in self.ev[nm])

    def link(self, a, ka, b, kb, m=0):                                     # a の枠 s が、b の枠 s + m を消す
        self.kill.append((a, ka, b, kb, int(m))); self.ev[a].append(ka); self.ev[b].append(kb); self.nb.setdefault(a, set()).add(b); self.nb.setdefault(b, set()).add(a)

    def gate(self, nm, src, reach=(6, 150)):
        """新しい列 nm を、src に消される銃の列として置く（枠の番号は src と同じ）"""
        for _ in range(20000):
            ds = R.perp(self.L[src][0]); d = ds[self.rng.integers(4)]; LK = R.LK(self.L[src][0], d); L = LK[self.rng.integers(len(LK))]; k = int(self.rng.integers(*reach))
            if not self.spaced(src, k):
                continue
            kb = -int(self.rng.integers(6, 60)); t, q = after(self.L[src], L, k); l = (d, int(t) - P * kb, q - 15 * kb * V(*d))      # 新しい列の kb の場所で消される
            if self.free({nm: l}, [(src, nm)]):
                self.put(nm, l, self.o[src]); self.link(src, k, nm, kb); return
        raise RuntimeError(f"置けない {nm}")

    def under(self, nm, dst, kz=(-300, -20)):
        """dst を消す新しい列 nm を置く"""
        for _ in range(20000):
            ds = R.perp(self.L[dst][0]); d = ds[self.rng.integers(4)]; LK = R.LK(d, self.L[dst][0]); L = LK[self.rng.integers(len(LK))]; k = int(self.rng.integers(*kz))
            if not self.spaced(dst, k):
                continue
            ka = int(self.rng.integers(6, 60)); d, t, q = before(self.L[dst], L, k, d); l = (d, int(t) - P * ka, q - 15 * ka * V(*d))
            if self.free({nm: l}, [(nm, dst)]):
                self.put(nm, l, self.o[dst]); self.link(nm, ka, dst, k); return
        raise RuntimeError(f"置けない {nm}")

    def route(self, src, dst, adv, n=2, kmax=500, tries=40, wa=None, wb=None, sec=5):
        """src のコマ f の信号で、dst のコマ f + adv を消す（中継 n 台、n は偶数）"""
        m = self.o[dst] - self.o[src] + self.N * adv; wa = wa or (25 if src.startswith("T") else 6, kmax); wb = wb or (-kmax, -20 if dst[0] in "TAW" else -6); c = 0; t0 = time.time()
        for _ in range(tries):
            for r in R.chains(self.rng, self.L[src], self.L[dst], n, wa, wb, (m,), M=20000, kmax=kmax, cap=20, turn=True, stop=lambda: time.time() - t0 > sec):
                if r is None or time.time() - t0 > sec:
                    break
                ls, ka, kb, _, ks = r; c += 1
                if not self.spaced(src, ka) or not self.spaced(dst, kb):
                    continue
                self.cnt = getattr(self, "cnt", 0) + 1; nms = [f"r{self.cnt}_{i}" for i in range(n)]; ch = [src] + nms + [dst]
                if not self.free(dict(zip(nms, ls)), list(zip(ch, ch[1:]))):
                    continue
                for x, l in zip(nms, ls):
                    self.put(x, l, self.o[src])
                pos = [ka] + ks
                for i in range(n):
                    self.link(ch[i], pos[i], nms[i], 0)
                self.link(nms[-1], pos[-1], dst, kb, m); return
        raise RuntimeError(f"つなげない {src} → {dst} m={m} 候補 {c}")

    def connect(self, a, b, adv, t_end):
        """a から b へつなぐ。だめなら、否定を 2 回はさんで出発点か到着点を別の場所へ移してから、もう一度試す（値は変わらない）"""
        why = "届く道のりの組がない"
        for trial in range(9):
            u = (self.L[b][1] - self.L[a][1] + GP * self.N * adv) / P        # 使える時間（15 マス単位の道のり）
            for n, km in ((2, 500), (4, 500), (2, 1000), (4, 1000), (6, 1000), (4, 1500), (6, 1500), (8, 1500), (2, 3000), (4, 3000), (8, 3000), (4, 6000), (6, 6000), (8, 6000)):
                km = int(km * max(1, self.N / 4800))
                if u / (n + 1) > km * .8 or time.time() > t_end:            # 道のりが長すぎて届かない組は飛ばす
                    continue
                try:
                    self.route(a, b, adv, n, kmax=km, tries=1, sec=2 + trial); return n, trial, ""
                except RuntimeError as e:
                    why = str(e)
                    if os.environ.get("TRACE"):
                        print("   ", trial, n, km, int(u), why, "近すぎる場所", self.ev[a], self.ev[b], round(time.time() - t_end), flush=True)
            if time.time() > t_end:
                break
            self.cnt = getattr(self, "cnt", 0) + 1; g = f"g{self.cnt}_"
            try:
                if trial % 2 == 0:
                    self.gate(g + "0", a, (25 if a[0] == "T" else 6, 150)); self.gate(g + "1", g + "0"); a = g + "1"
                else:
                    self.under(g + "0", b, (-300, -20 if b[0] in "TAW" else -6)); self.under(g + "1", g + "0", (-150, -6)); b = g + "1"
            except RuntimeError as e:                                       # まわりが混んでいて置き直せない。次は反対側を試す
                why = str(e)
        return None, trial, why


STAGE = {"U": 0, "NOP": 1, "R": 2, "NC": 3, "NSEL": 4, "V": 6, "Z": 6}      # 列の場所 0 に来る時刻の目安（1 コマの 1/7 を 1 とする）。カウンターは 5


def compile_(o, prog, N, seed, span=1500):
    rng = np.random.default_rng(seed); net = Net(N, rng); L, inp, own, pat = module(o); only_checked(); regs = sorted({i[1] for i in prog}); ins = ["A0", "A1", "W0", "W1", "W2"]
    net.pat, net.regs, net.prog, net.base = pat, regs, prog, {}; net.cache = net.arrays()
    for r in regs:                                                          # カウンターの部品（中の間隔は、部品ごとの計算で確かめてある）
        for _ in range(1000):
            Q, t = rng.integers(-span, span, 3), int(5 * N * GP / 7 + rng.integers(0, 48)); new = {f"{k}.{r}": (d, a + t, np.asarray(q) + Q) for k, (d, a, q) in {**inp, **own}.items()}; ks = list(new)
            if net.free(new, [(a, b) for a in ks for b in ks]):
                break
        else:
            raise RuntimeError("カウンターが置けない")
        net.base[r] = (Q.tolist(), t)
        for k, l in new.items():
            net.put(k, l, 0)
    def new_gun(nm, stage):                                                 # 空いた所に銃の列を置く
        while True:
            l = (DD[rng.integers(6)], int(STAGE[stage] * N * GP / 7 + rng.integers(0, 960)), rng.integers(-span, span, 3))
            if net.free({nm: l}, []):
                net.put(nm, l, 0); return
    for j in range(len(prog)):
        new_gun(f"U{j}", "U"); net.gate(f"S{j}", f"U{j}")
    net.under("START", "U0")                                                # 始めの合図：コマ 0 の N 隻だけが並ぶ、銃のない列
    todo = []
    for r in regs:                                                          # 引き込み口：入り口の列を消す列 I と、それを消す列 J（値は J と同じ）
        net.under(f"NT{r}", f"T.{r}"); net.gate(f"NQ{r}", f"T.{r}", (25, 150))
        for l in ins:
            net.under(f"I{l}.{r}", f"{l}.{r}"); net.under(f"J{l}.{r}", f"I{l}.{r}", (-150, -6))
    for r in regs:
        new_gun(f"NSEL{r}", "NSEL")
        for l in ins:
            net.gate(f"X{l}.{r}", f"NSEL{r}"); todo.append((f"X{l}.{r}", f"J{l}.{r}", 0))
    ops = {s for i in prog for s in ("+" if i[0] == "inc" else "-")}
    for l in ins:
        new_gun(f"NC{l}", "NC"); todo += [(f"NC{l}", f"X{l}.{r}", 0) for r in regs]
    for s in sorted(ops):
        new_gun(f"NOP{s}", "NOP")
        for l in ins:
            if pat[s][l]:                                                   # 型の輪：R が型（空ける枠に宇宙船）、R' がその否定
                new_gun(f"R{l}{s}", "R"); net.gate(f"R'{l}{s}", f"R{l}{s}"); net.gate(f"D{l}{s}", f"R'{l}{s}"); todo += [(f"R'{l}{s}", f"R{l}{s}", 1, "輪"), (f"NOP{s}", f"D{l}{s}", 0), (f"D{l}{s}", f"NC{l}", 0)]
    for j, i in enumerate(prog):
        if i[0] == "inc":
            todo += [(f"S{j}", f"NSEL{i[1]}", 0), (f"S{j}", "NOP+", 0)] + ([(f"S{j}", f"U{i[2]}", 1)] if i[2] != "H" else [])
        else:
            r = i[1]; new_gun(f"V{j}", "V"); new_gun(f"Z{j}", "Z"); todo += [(f"U{j}", f"V{j}", 0), (f"U{j}", f"Z{j}", 0), (f"S{j}", f"NT{r}", 0), (f"NQ{r}", f"V{j}", 0), (f"T.{r}", f"Z{j}", 0), (f"V{j}", f"NSEL{r}", 1), (f"V{j}", "NOP-", 1)]
            todo += [(f"V{j}", f"U{i[3]}", 2)] if i[3] != "H" else []; todo += [(f"Z{j}", f"U{i[2]}", 1)] if i[2] != "H" else []
    return net, todo


if __name__ == "__main__":
    o, name, N, seed, sec = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5]); span = int(sys.argv[6]) if len(sys.argv) > 6 else 1500; t0 = time.time(); net, todo = compile_(o, MACHINES[name], N, seed, span)
    print("列", len(net.L), "つなぐ所", len(todo), round(time.time() - t0, 1), "秒", flush=True); bad = 0
    todo.sort(key=lambda x: (x[1][0] != "J", "." not in x[0], len(x) < 4, -net.L[x[0]][1]))      # 混んでいる所から
    for k, (a, b, adv, *_) in enumerate(todo):
        t = time.time(); n, trial, msg = net.connect(a, b, adv, t0 + sec); bad += n is None
        if n is None or trial or k % 20 == 0:
            print(k, a, "→", b, adv, f"中継 {n} 置き直し {trial}" if n else "★" + msg, round(time.time() - t, 1), "秒", round(time.time() - t0), flush=True)
        if time.time() - t0 > sec:
            break
    print("列", len(net.L), "失敗", bad, "残り", len(todo) - k - 1, round(time.time() - t0), "秒"); pickle.dump(dict(L=net.L, kill=net.kill, ev=net.ev, N=N, prog=net.prog, base=net.base, pat=net.pat, regs=net.regs), open(os.path.join(o, f"compile_{name}{'' if not bad and not todo[k + 1:] else '_途中'}.pkl"), "wb"))
