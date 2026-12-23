"""3,6/5：カウンターの部品 1 個（銃 11 台と入り口 6 本）を、静かな状態 → 操作 → 静かな状態 で動かし、毎世代、
どのセルも「列の通り道」か「乱れの箱」の中にあることと、終わりの形が、静物の位置のほかは始めと同じであることを確かめる。
比べる 2 つの時刻は 48 世代の倍数だけ離す。さらに T では、判定の宇宙船が、数 0 なら 1 隻も通り抜けず、1 以上なら全部通り抜けることと、信号線の宇宙船が 1 隻も欠けないことと、
判定の宇宙船が続いている間、静物のまわり（横 130 マス以内）が 48 世代ごとにまったく同じ形に戻ること（だから何隻続いても同じ）も確かめる。
線 EXIT（部品の中でいちばん先にある列や箱より 25 マス以上先）より先には、その列の無傷の宇宙船しかないことも、4 世代ごとに確かめる。1 世代に 1 マスしか伝わらないので、間の世代でも、線から 4 マス先（証明の「出口」）では同じことが言える。
手前側も同じように見る：入り口の列の線 ENTRY より手前には、入ってくる無傷の宇宙船しかないこと、K の銃の箱より後ろと、L の 2 台の銃の両方の箱より後ろには、後ろ向きの無傷の宇宙船しかないこと。
±1 では、ずらす列を全部過ぎた宇宙船の群れが、予定の群れ（logic36_flight.py が、数がいくつでも同じに飛ぶことを確かめる群れ）と全部のセルで同じことも見る。L の 2 台の銃の後ろ向きの 2 列が、いつも 3 マス以上離れていることも見る。
静かな状態：信号線と門の列には全部の枠に宇宙船があり、0 の判定の列には 1 隻もない。
usage: python -X utf8 logic36_module_proof.py DIR 操作(+,-,T) はじめの数"""
import json
import os
import sys
import time

import numpy as np

import logic36_module2 as M2
import logic36_module3 as M
import logic36_r110 as R
from logic36 import GP, P
from logic36_circuit import SH, V, Z as V3
from logic36_compile import IT, module
from logic36_kinds import wait_ac

LATE = int(os.environ.get("LATE", 90))                                                                   # 操作を始める枠。それまでに静かな状態ができあがる
TAG = "" if LATE % 2 == 0 else "b"
EXIT = {"T": 82, "A0": 93, "A1": 152, "W0": 1877, "W1": 2157, "W2": 2132, "K": 45}                  # 列の決めた点から、進む向きに測った線の場所。ほかの列や箱より先にあることは logic36_bounds.py の 9 で確かめる
ENTRY = {"T": 15, "A0": -36, "A1": -34, "W0": 1812, "W1": 452, "W2": 499}                           # 同じく、入り口の列の手前側の線。ほかの列や箱に近づく所より手前にあることは logic36_bounds.py の 9 で確かめる
REG = 330                                                                   # 部品のまわり。これより外へ出た宇宙船は、列の通り道の中にあることを確かめてから除く


def tails(L, lines):
    """銃の後ろの線。列の決めた点から、進む向きに測る。銃の箱は、銃の場所から -51 マスまで。L0 の後ろ向きの宇宙船は、すぐ横の L1 の列とすれちがう間は一時的に乱れるので、L は 2 台の銃の両方より後ろで見る"""
    dk = min(L.k.values()) - 14 - M2.KA; return {n: -180 - 56 if n[0] == "K" else 15 * (dk - 75) - 56 for n in lines if n[0] in "KL"}


def main(o, op, n0, rec=1, it=IT):
    t0 = time.time(); L, inp, own, pat = module(o, rec, it); B = np.array(L.D["block"], np.int64); lines = {**inp, **own}; low = min(L.k.values()); zlo = 15 * (low - 34) - 60
    f = {"+": 1, "-": -1, "T": 0}[op]; _, _, T0, T1 = M.real(L, (f,) if f else (0,), 160, 144, -75, {h: 12 for h in L.X}, [inp["A0"], inp["A1"]]); K = []
    dk = low - 14 - M2.KA
    for l, kz in ((0, M2.KA), (1, -75)):
        t, q = L.lane[l]; K.append(R.place((M.Z, t + P * (kz + dk) - T0, q + V(0, 0, 15 * (kz + dk))), 0)[0])
    for h, (d, a, p) in L.X.items():
        K.append(R.place((d, a - P * 12 - T0, p - 15 * 12 * V(*d)), 0)[0])
    S, first, last = [], 10**9, 0
    for nm, (d, t, q) in inp.items():
        i = R.ax(d); gap = {x + LATE for x in pat[op][nm]} if f and nm != "T" else set(); far = {"T": 160, "A0": 160, "A1": 160}.get(nm, 60 + abs(int(q[i])))
        g = gap if nm != "T" else set() if f else set(range(LATE, LATE + 12))
        if g:                                                               # この入り口で、静かな状態と違う枠が入る時刻の初めと終わり
            first = min(first, int(t + GP * min(g) - far / .75)); last = max(last, int(t + GP * max(g)))
        for s in range((T0 - t) // GP - 80, LATE + 340):
            if (nm == "T" and (f or not LATE <= s < LATE + 12)) or (nm != "T" and s in gap):
                continue
            S.append((d, t + GP * s, q, int(np.floor(t + GP * s - far / .75))))        # 入り口の列の、部品の手前から入れる
    end = last + (3600 if f else 1500) + 20 * n0; quiet = first - 8 - (first - 8 - end) % (2 * GP); before = None      # quiet：違う枠が 1 つも入っていない最後の時刻（終わりと同じ位相）
    # 信号線は下へ約 2200 マス進むので、±1 では最後のすき間が抜けるまで約 3300 世代かかる
    S.sort(key=lambda x: x[3]); e = np.concatenate(K + [B + [0, 0, 15 * n0]]); T, i = T0, 0; box = []; sp = np.zeros(0, np.int64); ref = None; bad = 0
    ax = np.array([R.ax(l[0]) for l in lines.values()]); Q = np.array([l[2] for l in lines.values()])
    def off(c):                                                             # どの列の通り道（基準位置から -2〜+7）にも入らないセル
        m = np.ones(len(c), bool)
        for a, q in zip(ax, Q):
            u = np.delete(c - q, a, 1); m &= ((u < -2) | (u > 7)).any(1)
        return m
    def exits(e, T):
        """(出口より先にある、無傷の宇宙船でないセルの数, 列ごとの無傷の宇宙船の枠)"""
        n, got = 0, {}; inside = (np.abs(e[:, :2]) < 290).all(1) & (e[:, 2] > zlo + 60)      # 計算の範囲の端（40 世代ごとに切る所）の近くは見ない
        for nm, (d, t, q) in lines.items():
            if nm[0] != "L":
                i = R.ax(d); sg = int(np.sum(d)); u = e - q; w = np.delete(u, i, 1); k = u[:, i] * sg; lim = EXIT.get(nm, EXIT["K"]); m = (k > lim - 20) & (w >= -2).all(1) & (w <= 7).all(1)
                if (m & inside & (k > lim)).any():
                    c, k = set(map(tuple, e[m].tolist())), k[m]; left = set(map(tuple, e[m & inside & (u[:, i] * sg > lim)].tolist()))
                    for s in range(int((T - t - (k.max() + 30) / .75) // GP), int((T - t - (k.min() - 30) / .75) // GP) + 2):
                        y = set(map(tuple, (SH[d].at(T - t - GP * s) + q).tolist()))
                        if y <= c:
                            left -= y; got.setdefault(nm, set()).add(s)
                    n += len(left)
        return n, got
    ref = {d: [frozenset(map(tuple, SH[d].at(k).tolist())) for k in range(P)] for d in SH}; tail = tails(L, lines); fd = fc = 0
    on = [(L.ln[l, c], s + LATE) for A, _ in [L.ships((f,), 0, 160, 144)] for l in (0, 1) for s, c in A[l] if c is not None] if f else []

    def fleet(e, T):
        """±1 で静物へ向かう群れ：ずらす列を全部過ぎた所（高さ -440〜-40、横 45 マス以内）の全部のセルを、予定の群れ（logic36_flight.py と同じもの）と比べる。戻り値：(違うセルの数, 予定のセルの数)"""
        w = lambda c: set(map(tuple, c[(np.abs(c[:, :2] - [0, 5]) < 45).all(1) & (c[:, 2] >= -440) & (c[:, 2] <= -40)].tolist())); y = w(np.concatenate([SH[V3].at(T - q[0] - GP * s) + q[1] for q, s in on])); return len(w(e) ^ y), len(y)

    def front(e, T):
        """手前側の線より手前にある、(無傷の宇宙船でないセルの数, 見た宇宙船ののべの数)"""
        n, got = 0, 0; inside = (np.abs(e[:, :2]) < 290).all(1) & (e[:, 2] > zlo + 60)
        for nm, (d, t, q) in lines.items():
            i = R.ax(d); sg = int(np.sum(d)); u = e - q; w = np.delete(u, i, 1); k = u[:, i] * sg; lim = ENTRY.get(nm, tail.get(nm)); m = (w >= -2).all(1) & (w <= 7).all(1) & (k < lim + 25); a = m & inside & (k < lim)
            if a.any():
                c = set(map(tuple, e[m].tolist())); left = set(map(tuple, e[a].tolist())); q = [int(x) for x in q]
                if nm not in ENTRY and nm not in rear:                      # 後ろ向きの宇宙船の時刻：はじめの 1 回だけ、20 通りの形を合わせて探す。銃は 48 世代ごとに撃つので、あとは時刻から場所が決まる
                    v = tuple(-int(x) for x in d); o0 = [0 if h == i else q[h] for h in range(3)]
                    for x in sorted(c, key=lambda x: x[i]):
                        for h, y in enumerate(ref[v]):
                            z = list(o0); z[i] = x[i] - min(p[i] for p in y); y = {(p[0] + z[0], p[1] + z[1], p[2] + z[2]) for p in y}
                            if nm not in rear and x in y and y <= c:
                                rear[nm] = (v, T - h, z)                    # 時刻 T - h に、形 0 で z にいる
                D1, t1, q1 = rear.get(nm, (d, t, q)); g1 = int(np.sum(D1)); r = (e[a][:, i] - q1[i]) * g1
                Y = [set(map(tuple, (SH[D1].at(T - t1 - GP * s) + q1).tolist())) for s in range(int((T - t1 - (r.max() + 30) / .75) // GP), int((T - t1 - (r.min() - 30) / .75) // GP) + 2)]
                for y in Y:
                    if y <= c and y & left:
                        left -= y; got += 1
                n += len(left)
        return n, got
    rear = {}; fj = fn = 0; junk, out, nx = 0, {}, 0; seen = {}; look = {}                                                    # 判定の宇宙船は静物の約 150 マス先、信号線の宇宙船は約 600 マス下で見る
    if op == "T":
        for nm, sl, dt in [("T", range(LATE, LATE + 12), 200)] + [(w, range(LATE - 25, LATE + 25), 800) for w in ("W0", "W1", "W2")]:
            for s in sl:
                look.setdefault(int(inp[nm][1] + GP * s + dt), []).append((nm, dt))
    mid = [int(inp["T"][1] + GP * (LATE + 7) + k * GP) for k in range(3)] if op == "T" else []; snap = []
    while T < end:
        add = []
        while i < len(S) and S[i][3] <= T:
            d, r, q, _ = S[i]; i += 1; c = SH[d].at(T - r) + q
            if np.abs(c[:, :2]).max() < REG + 40 and c[:, 2].min() > zlo - 40:
                add.append(c)
        if add:
            e = np.unique(np.concatenate([e] + add), axis=0)
        e = M2.run(e, 1, 200000); T += 1; m = off(e); c = e[m]
        for nm, dt in look.get(T, []):
            seen.setdefault(nm, []).append(set(map(tuple, (SH[inp[nm][0]].at(dt) + inp[nm][2]).tolist())) <= set(map(tuple, e.tolist())))
        if T in mid:
            snap.append(set(map(tuple, e[(np.abs(e[:, :2]) < 130).all(1) & (e[:, 2] > zlo + 60)].tolist())))
        if T >= quiet and T % 4 == 0:
            x, g = front(e, T); fj += x; fn += g; x, g = exits(e, T); junk += x; nx += 1; [out.setdefault(k, set()).update(v) for k, v in g.items()]
            if f:
                x, g = fleet(e, T); fd += x; fc += g
        if len(c):
            sp = np.unique(np.concatenate([sp, ((c[:, 0] + 1024) << 32) | ((c[:, 1] + 1024) << 20) | (c[:, 2] + 8192)]))
        if T % 40 == 0:
            e = M2.far_drop(e, zlo, REG); wait_ac()                          # 電源が外れている間は待つ
        if T == quiet - GP:
            before2 = e.copy()                                              # 静かな状態の、もう 1 つの位相（48 世代ずれ）
        if T == quiet:
            before = e.copy()
        if T % 1000 == 0:
            print(op, n0, "時刻", T, "/", end, "セル", len(e), "乱れの場所", len(sp), round(time.time() - t0), flush=True)
    if op == "T":
        got = {k: (sum(v), len(v)) for k, v in seen.items()}; ok = got["T"] == (12 if n0 else 0, 12) and all(a == b for k, (a, b) in got.items() if k != "T"); print("通り抜けた数", n0, got, "★ 合格" if ok else "不合格", flush=True)
    ok = not junk and nx > 0 and (op != "T" or n0 > 0 or "T" not in out); print("出口より先の、無傷の宇宙船でないセル", junk, "（調べた時刻", nx, "回）、出口を通った宇宙船", {k: len(v) for k, v in sorted(out.items())}, "★ 出口は無傷だけ" if ok else "不合格", flush=True); print("手前側の、無傷の宇宙船でないセル", fj, "、見た宇宙船（のべ）", fn, "★ 手前側も無傷だけ" if not fj and fn else "不合格", flush=True)
    if f:
        print("ずらす列を過ぎた群れと、予定の群れとの違い", fd, "（比べたセル、のべ", fc, "）", "★ 群れは予定どおり" if not fd and fc else "不合格", flush=True)
    two = [[SH[v].at(t - t1 - GP * s) + z for s in range(-8, 9)] for t in range(GP) for v, t1, z in (rear["L0"], rear["L1"])]; gap = min(int(np.abs(x[:, None] - y[None]).max(2).min()) for h in range(GP) for x in two[2 * h] for y in two[2 * h + 1]); print("L0 と L1 の後ろ向きの宇宙船の、セルの座標の差は", gap, "以上", "★ 後ろの 2 列は離れている" if gap >= 4 else "不合格", flush=True)      # 差 4 以上 = 間が 3 マス以上
    if snap:
        x = [len(snap[0] ^ y) for y in snap[1:]]; print("判定が続く間、48 世代ごとの違い", n0, "セル", len(snap[0]), x, "★ 同じ形に戻る" if len(x) == 2 and not any(x) else "不合格", flush=True)
    c = np.stack([(sp >> 32) - 1024, ((sp >> 20) & 4095) - 1024, (sp & ((1 << 20) - 1)) - 8192], 1); np.save(os.path.join(o, f"module_splash_{op}{n0}{TAG}.npy"), c)
    np.save(os.path.join(o, f"module_end_{op}{n0}{TAG}.npy"), e); cut = lambda x: x[(np.abs(x[:, :2]) < 290).all(1) & (x[:, 2] > zlo + 60)]; st = lambda x, n: set(map(tuple, cut(x).tolist())) - set(map(tuple, (B + [0, 0, 15 * n]).tolist()))
    assert st(before, n0) | set(map(tuple, (B + [0, 0, 15 * n0]).tolist())) == set(map(tuple, cut(before).tolist())), "操作の前に静物がない"
    d2 = len(st(before2, n0) ^ st(e, n0 + f)); print("位相が 48 世代ずれた静かな状態との違い", d2, "★ 一致" if not d2 else "", "2 つの位相の違い", len(st(before, n0) ^ st(before2, n0)))
    df = np.array(sorted(st(before, n0) ^ st(e, n0 + f))); print("静かな時刻", quiet, "終わり", end, "静物のほかの違い", len(df), "★ 静かな状態に戻った" if not len(df) else (df.min(0).tolist(), df.max(0).tolist()))
    print(op, n0, "終わり", len(e), "世代", T - T0, "静物", M2.same(e[(np.abs(e[:, :2] - [0, 5]).max(1) < 45) & (e[:, 2] > -100)], B + [0, 0, 15 * (n0 + f)]), round(time.time() - t0), "秒", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]))
