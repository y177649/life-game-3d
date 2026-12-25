"""3,6/5：カウンター機械の全体を、有限個のセルから始めて、世代ごとに丸ごと計算する（近似なし。計算の方法は logic36_cluster.py）。
はじめの形は PROOF_TURING.md の「有限個のセルから始められること」のとおり：命令が 1 つも動いていない回路の、ある時刻の形から、いちばん先の衝突より先の宇宙船を除いたもの。
  銃、銃とその先の衝突の間にいる宇宙船、衝突の途中の宇宙船（300 世代前から局所的に計算する）、カウンター（静かな状態になるまで先に計算する）、START の N 隻
途中では、どの列でも、いちばん先の衝突を過ぎた宇宙船と、銃が後ろへ撃った宇宙船だけを取り除く（ほかの列とは 12 マス以上離れていて、何ともぶつからない）。
usage: python -X utf8 logic36_whole.py DIR 置き方 はじめの数,… コマの数 [記録.json [再開する途中の形.npz]]"""
import json
import sys
import time

import numpy as np

import logic36_module2 as M2
import logic36_module3 as M
import logic36_r110 as R
from logic36 import GP, P
from logic36_circuit import SH, V
from logic36_cluster import Board
from logic36_compile import module, part_of
from logic36_layout_proof import check, settle
from logic36_logic import read_layout, simulate

REG, PER = 330, 96


def at(l, s, t):
    return SH[l[0]].at(int(t - l[1] - GP * s)) + np.asarray(l[2])


def counter_state(o, Tm, n0, log=print):
    """静かなカウンター（数 n0）の、部品の時刻 Tm での形と、入り口の列ごとの「もう入った枠」の上限。Tm + 96 の倍数 の時刻まで計算して、枠をずらす"""
    L, inp, own, _ = module(o); B = np.array(L.D["block"], np.int64); low = min(L.k.values()); zlo = 15 * (low - 34) - 60; _, _, T0, _ = M.real(L, (0,), 160, 144, -75, {h: 12 for h in L.X}, [inp["A0"], inp["A1"]]); K = []; dk = low - 14 - M2.KA
    for l, kz in ((0, M2.KA), (1, -75)):
        t, q = L.lane[l]; K.append(R.place((M.Z, t + P * (kz + dk) - T0, q + V(0, 0, 15 * (kz + dk))), 0)[0])
    for h, (d, a, p) in L.X.items():
        K.append(R.place((d, a - P * 12 - T0, p - 15 * 12 * V(*d)), 0)[0])
    end = T0 + 7000; end += (Tm - end) % PER; ent = lambda nm, s: int(inp[nm][1] + GP * s - (160 if nm[0] in "TA" else 60 + abs(int(inp[nm][2][R.ax(inp[nm][0])]))) / .75); S = sorted((ent(nm, s), nm, s) for nm in inp if nm != "T" for s in range((T0 - inp[nm][1]) // GP - 80, end // GP + 100) if ent(nm, s) <= end)
    b = Board(); b.t = T0; b.add(np.concatenate(K + [B + [0, 0, 15 * n0]])); i = 0
    while True:
        add = []
        while i < len(S) and S[i][0] < b.t + b.n:                           # 早めに置いても、入り口の手前には何もない
            c = at(inp[S[i][1]], S[i][2], b.t); i += 1
            if np.abs(c[:, :2]).max() < REG + 40 and c[:, 2].min() > zlo - 40:
                add.append(c)
        if add:
            b.add(np.concatenate(add))
        if b.t + b.n > end:
            break
        b.step()
        if b.t % 200 < b.n:
            keep = (np.abs(b.pos[:, :2]) < REG).all(1) & (b.pos[:, 2] > zlo); b.id, b.pos = b.id[keep], b.pos[keep]
    e = M2.run(b.cells(), end - b.t, 10**7) if end > b.t else b.cells(); cut = lambda x: set(map(tuple, x[(x[:, 0] > -250) & (x[:, 0] < 100) & (np.abs(x[:, 1]) < 250) & (x[:, 2] > zlo + 120) & (x[:, 2] < 0)].tolist()))
    assert cut(e) == cut(M2.run(e, GP, 10**7)), "カウンターが静かな状態に落ち着いていない"      # 48 世代で同じ形に戻るか（端の、あとから宇宙船を足していく所は除く）
    top = e[(np.abs(e[:, :2] - [0, 5]).max(1) < 45) & (e[:, 2] > -100)]; assert M2.same(top, B + [0, 0, 15 * n0]), "静物のまわりに、静物のほかのセルがある"      # 正しくない静かな状態（ごみが残る）でないか
    sh = (Tm - end) // GP; assert (Tm - end) % PER == 0
    lim = {nm: max(s for t, n, s in S if n == nm) + sh for nm in inp if nm != "T"}; log("カウンター", n0, "部品の時刻", Tm, "計算した時刻", end, "セル", len(e), flush=True); return e, lim


class Quiet:
    """命令が 1 つも動いていないときの、列の枠 φ の宇宙船の有無"""

    def __init__(self, D):
        self.D, self.N, self.K = D, D["N"], {}; self.memo = {}
        for a, ka, b, kb, m in D["kill"]:
            assert m % self.N == 0; self.K.setdefault(b, []).append((kb, a, ka))

    def alive(self, n, k):
        """列 n の場所 k（15 マス単位）より手前の衝突を全部過ぎたあと、残っている φ"""
        ev = tuple(sorted((kb, a, ka) for kb, a, ka in self.K.get(n, []) if kb < k)); key = (n, len(ev))
        if key not in self.memo:
            v = np.ones(self.N, bool)
            if n == "START":
                v[:] = False
            elif n[0] == "R" and n[1] != "'" and ev:
                v[:] = False; v[np.array(self.D["pat"][n[-1]][n[1:-1]]) + 140] = True          # 型の輪
            elif n[0] == "U" and n[1:].isdigit():
                pass                                                        # 状態の信号は消されていない
            else:
                for kb, a, ka in ev:
                    v &= ~self.alive(a, ka)
            self.memo[key] = v
        return self.memo[key]

    def check(self):
        """決めておいた輪と状態の値が、論理式と合うか"""
        for n in self.D["L"]:
            if n != "START" and (n[0] == "R" and n[1] != "'" or n[0] == "U" and n[1:].isdigit()):
                v = np.ones(self.N, bool)
                for kb, a, ka in self.K[n]:
                    v &= ~self.alive(a, ka)
                assert np.array_equal(v, self.alive(n, 1e9)), n


def fresh(c, l, s0, T0, taken):
    """銃のセル c（撃ったばかりの枠 s0 の宇宙船を含む）。その宇宙船がもう「衝突の途中」に入っているとき（taken。銃が最初の衝突のすぐ手前にある配置）は、二重にならないように銃のほうから除く"""
    if not taken:
        return c
    y = at(l, s0, T0); w = (c[:, None] == y[None]).all(2); assert (w.sum(0) == 1).all(), "銃から出た宇宙船が、銃の計算の中で無傷でない"; return c[~w.any(1)]


def start(o, D, n0, log=print, lead=800, ships=None):
    """(盤面, 始まりの時刻, 銃の場所)。始まりの時刻は、START が最初の衝突の場所を通る lead 世代前。
    ships にリストを渡すと、列を飛んでいる途中の宇宙船 (列, 枠) は、盤面に入れずにそこへ足す（大きい機械で、全部のセルの一覧を作らないため。logic36_u22.py）"""
    bad = check(o, D)[0]; D = D if bad else settle(D); L, kill, N = D["L"], D["kill"], D["N"]; bad, s, G = (bad, None, None) if bad else check(o, D); log("間隔の検査", "★ 合格" if not bad else bad[:5], s, flush=True); assert not bad
    Q = Quiet(D); Q.check(); hit = min(L[b][1] + P * kb + GP * m for a, ka, b, kb, m in kill if a == "START"); T0 = int(hit) - lead; ev = {n: [] for n in L}; mid = {n: set() for n in L}; C, NM = [], []; b = Board(); b.t = T0
    for a, ka, c, kb, m in kill:
        ev[a].append(ka); ev[c].append(kb)
    pre = lambda n, s: (T0 - L[n][1] - GP * s) / P                          # 時刻 T0 に枠 s がいる場所
    has = lambda n, s, k: 0 <= s < N if n == "START" else bool(Q.alive(n, k)[s % N])
    MID = []
    for a, ka, c, kb, m in kill:                                            # 衝突の途中にいる枠
        for s in range(int((T0 - L[c][1] - P * kb - 3.3 * P) // GP) - 1, int((T0 - L[c][1] - P * kb + 1.6 * P) // GP) + 2):
            if -1.5 < pre(c, s) - kb < 3.3:
                mid[a].add(s - m); mid[c].add(s); MID.append(({(a, s - m): ka, (c, s): kb}, f"衝突 {a} {ka} {c} {kb}"))
    grp = []                                                                # 同じ宇宙船が出てくる衝突は、まとめて計算する
    for d, nm in MID:
        near = [g for g in grp if g[0].keys() & d.keys()]; grp = [g for g in grp if not (g[0].keys() & d.keys())]; d = dict(d)
        for g in near:
            d = {x: min(d.get(x, 10**9), g[0].get(x, 10**9)) for x in d.keys() | g[0].keys()}; nm += "・" + g[1]
        grp.append((d, nm))
    for d, nm in grp:
        w = [at(L[n], x, T0 - 300) for (n, x), k in d.items() if has(n, x, k)]      # k：この宇宙船が出てくる、いちばん手前の衝突の場所
        if w:
            x = Board(); x.add(np.concatenate(w)); [x.step() for _ in range(300 // x.n)]; C.append(x.cells()); NM.append(nm)
    for r, (q, t) in D["base"].items():
        e, lim = counter_state(o, T0 - t, n0[r], log); C.append(e + np.array(q)); NM.append(f"カウンター {r}")
        for nm, s in lim.items():
            mid[f"{nm}.{r}"] |= {("<=", s)}
    for n, l in L.items():
        if n[0] in "LK" and "." in n:
            continue
        done = next((x[1] for x in mid[n] if isinstance(x, tuple)), None); s1 = N - 1; end = max(ev[n]) + 5 if done is None else 0       # 入り口の列は、部品に入る手前まで（入ったものは部品の計算にいる）
        if n != "START":
            d, t, q = l; c, s0 = R.place((d, int(t + P * G[n] - T0 + GP), np.asarray(q) + 15 * G[n] * V(*d)), 0); C.append(fresh(M2.run(c, GP, 10**6), l, s0, T0, s0 in mid[n])); NM.append(f"銃 {n} 枠 {s0} 場所 {G[n]}"); s1 = s0 - 1       # 48 世代前に置いて動かす（撃ったばかりの宇宙船と芯が接している瞬間があるため）
        for s in range(0 if n == "START" else int((T0 - l[1] - P * end) // GP), s1 + 1):
            if s not in mid[n] and (done is None or s > done) and pre(n, s) < end and has(n, s, pre(n, s)):
                if ships is not None:
                    ships.append((n, s)); continue
                C.append(at(l, s, T0)); NM.append(f"宇宙船 {n} 枠 {s} 場所 {pre(n, s):.1f}")
    u = np.concatenate(C); x, k = np.unique(u, axis=0, return_counts=True)
    if len(x) < len(u):
        w = {}; [w.setdefault(tuple(y), []).append(nm) for c, nm in zip(C, NM) for y in c.tolist()]; raise RuntimeError(f"重なり {({tuple(v) for v in w.values() if len(v) > 1})}")
    b.add(u); return b, T0, G, ev


def cull_table(o, D, G, ev):
    """列ごとの (軸, 横の軸 2 つ, 向き, 残す範囲)。範囲の外の宇宙船は取り除いてよい"""
    L, inp, own, _ = module(o); low = min(L.k.values()); T = []
    for n, (d, t, q) in D["L"].items():
        a = R.ax(d); s = d[a]; q = np.asarray(q); x = n.split(".")[0]
        if x[0] == "L" and "." in n:
            lo, hi = low - 40, 10**7                                        # 静物へ向かう列は、上へは除かない
        elif part_of(n):
            lo, hi = (-45 if x[0] == "K" else G[n] - 8), max(ev[n] + [{"W": 190, "A": 45, "T": 45}.get(x[0], 45)]) + 6
        else:
            lo, hi = (G[n] - 8 if n != "START" else -10**7), max(ev[n]) + 6     # START は銃のない列なので、後ろに並ぶ宇宙船を残す
        T.append((a, *[i for i in range(3) if i != a], s, *q.tolist(), lo * 15, hi * 15))
    W = [(*(np.array(q) + [-6, -10, 0]).tolist(), *(np.array(q) + [12, 24, 15 * (low - 40)]).tolist()) for q, t in D["base"].values()]
    return np.array(T, np.int64), W                                         # W：カウンターの 2 本の線の下。並んで後ろへ飛ぶ 2 列の宇宙船だけがいる


def cull(b, TW):
    T, W = TW
    p, z = b.pos, b.size[b.id]; small = (z.max(1) <= 20); kill = np.zeros(len(p), bool)
    for a, u, v, s, *q, lo, hi in T:
        m = small & (p[:, u] >= q[u] - 2) & (p[:, u] + z[:, u] <= q[u] + 8) & (p[:, v] >= q[v] - 2) & (p[:, v] + z[:, v] <= q[v] + 8); k = (p[:, a] - q[a]) * s; kill |= m & ((k < lo) | (k > hi))
    for x0, y0, _, x1, y1, z1 in W:
        kill |= (p[:, 0] >= x0) & (p[:, 0] + z[:, 0] <= x1) & (p[:, 1] >= y0) & (p[:, 1] + z[:, 1] <= y1) & (p[:, 2] + z[:, 2] <= z1)
    b.id, b.pos = b.id[~kill], b.pos[~kill]; return int(kill.sum())


def counts(b, D, B):
    """静物の場所から読んだ数。動いている途中なら None"""
    s = B - B.min(0); s = s[np.lexsort(s.T[::-1])]; i = b.ids.get(s.astype(np.int16).tobytes()); out = []
    for r, (q, t) in sorted(D["base"].items()):
        c = b.pos[b.id == i] - B.min(0) - np.array(q); c = c[(c[:, :2] == 0).all(1) & (c[:, 2] % 15 == 0) & (c[:, 2] >= 0)]; out.append(int(c[0, 2] // 15) if len(c) == 1 else None)
    return out


if __name__ == "__main__":
    o, path, n0, F = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3].split(",")], int(sys.argv[4]); out = sys.argv[5] if len(sys.argv) > 5 else None; R.init(o); D = settle(read_layout(path)); t0 = time.time(); B = np.array(module(o)[0].D["block"], np.int64)
    end, log = simulate(D, n0, F); print("論理の計算：終わりの数", end, [(f, r, op, c) for f, r, op, c, st, part in log if op], flush=True)
    b, T0, G, ev = start(o, D, dict(zip(sorted(D["regs"]), n0))); CT = cull_table(o, D, G, ev); FR = D["N"] * GP; print("列", len(D["L"]), "銃", len(G), "はじめのセル", b.population(), "塊", len(b.id), "1 コマ", FR, "世代", round(time.time() - t0), "秒", flush=True); hist = []; prev = None; halt = [n for n in D["L"] if n[0] == "Z"]
    if out:
        ck = out.replace(".json", "_now.npz"); np.save(out.replace(".json", "_start.npy"), b.cells())
        if len(sys.argv) > 6:                                               # 途中から再開する
            z = np.load(sys.argv[6]); b = Board(); b.t = int(z["t"]); b.add(z["c"].astype(np.int64)); hist = [(int(a), [int(x) for x in v]) for a, v in zip(z["ht"], z["hc"])]; prev = hist[-1][1]; print("再開 世代", b.t - T0, hist, flush=True)
    from logic36_compare import compare                                     # 論理の計算が予想する宇宙船の有無と、1 隻ずつ照合する

    def agree():
        bad, k = compare(o, D, n0, F, b.t, b.cells(), G)
        if bad:
            raise RuntimeError(f"世代 {b.t - T0}：論理の予想と違う {({n: v[:2] for n, v in bad.items()})}")
        return k
    print("はじめの形の照合 ★ 一致", agree(), "隻", flush=True); tot = 0
    while b.t < T0 + FR * F:
        b.step()
        if (b.t - T0) % 400 < b.n:
            cull(b, CT); c = counts(b, D, B)
            if None not in c and c != prev:
                prev = c; hist.append((int(b.t - T0), c)); print("★ 数", c, "世代", b.t - T0, "コマ", round((b.t - T0) / FR, 2), round(time.time() - t0), "秒", flush=True)
        if (b.t - T0) % 9600 < b.n:
            tot += agree(); print("照合", tot, "隻 ★ 一致","世代", b.t - T0, "セル", b.population(), "塊", len(b.id), "形", len(b.shape), "組", len(b.group), "数", counts(b, D, B), round(time.time() - t0), "秒", flush=True)
            if out:
                np.savez_compressed(ck, t=b.t, c=b.cells().astype(np.int32), ht=[a for a, _ in hist], hc=[v for _, v in hist])
                json.dump(dict(layout=path, start=n0, T0=T0, gens=int(b.t - T0), counts=hist, logic=end, cells=b.population()), open(out, "w"))
