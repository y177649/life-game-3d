"""3,6/5：証明の文書（docs/PROOF_TURING.md）に書く数を計算する。
 1. 衝突：静かな時から次の静かな時までの 48 世代に、乱れの箱へ 3 マス以内に近づく枠は、続く 3 枠の中におさまるか（補題 3）
 2. 衝突：箱が、交わる点から 2 本の列に沿ってどこまで広がるか。同じ列の上の衝突を何マス離せばよいか。2 本に直角な向きへは、どこまで広がるか（補題 5）
    当たる 2 本の列の、2 本に直角な軸の座標（高さ）は、どこまで違うか（全部の向きで）
 3. カウンター：1 回の ±1 が使う枠の範囲と、静物へ向かう宇宙船が高さ 0 を通る時刻（補題 4）
 4. カウンター：静物のまわりの反応の箱（列の通り道の中のセルも含む）と長さ。ほかの列の通り道との距離（補題 4：数が大きいとき）
 5. カウンター：操作のコマの始まりから測って、静かな状態と違う枠が初めて部品に入る時刻と、静かな状態に戻ったと確かめた時刻（補題 4：操作どうしは重ならない）
 6. 判定の宇宙船が続けて当たっても、数 0 の静物の 4 セルは毎世代生きている（答えの読み方）
 7・8. 宇宙船のすき間と前の端、カウンターの中のものに近づく範囲（補題 1 の貼り合わせ）
9. カウンターの線（logic36_module_proof.py の EXIT と ENTRY）が、部品のほかの列や乱れの箱より 25 マス以上先（手前側では 25 マス以上手前）にあるか（補題 4：線の外には無傷の宇宙船だけ）
文書に書いた数（この中の LIMIT）を超えたら不合格にする。
usage: python -X utf8 logic36_bounds.py DIR"""
import json
import sys

import numpy as np

import logic36_kinds as K
import logic36_module2 as M2
import logic36_r110 as R
from logic36 import GP, P
from logic36_circuit import SH, V, Z
from logic36_compile import OPW, module
from logic36_layout_proof import BOXES, prism, splash
from logic36_module_proof import ENTRY, EXIT, tails

LIMIT = dict(枠=3, 衝突の間=45, 横=(-12, 17), 枠の範囲={"+": (27, 209), "-": (30, 144)}, 通る={"+": (140, 209.5), "-": (140, 143.5)}, 反応=((-3, -2, -31), (8, 17, 33)), 終わり=18, 高さの差=10, 静か=dict(op=11052, 始まり=1117, 判定の始まり=-213, 判定=1452))


def reaction(L, f, k):
    """数 k の静物に ±1（f）の宇宙船だけを当てる。予定どおりの宇宙船と静物を除いたセルの箱（静物の場所からの差）と、最後の宇宙船が高さ 0 を通ってから、静物までの 20k 世代を除いて、反応が終わるまでの世代"""
    B = np.array(L.D["block"], np.int64); A, _ = L.ships((f,), 0, 160, 144); on = [(L.ln[l, c], s) for l in (0, 1) for s, c in A[l] if c is not None]; key = lambda c: set(map(tuple, c.tolist())); fl = lambda t: [SH[Z].at(t - q[0] - GP * s) + q[1] for q, s in on]
    T = min(int(q[0] + GP * s - (q[1][2] + 100) * P / 15) for q, s in on); away = max(q[0] + GP * s - q[1][2] * P / 15 for q, s in on); e = np.concatenate(fl(T) + [B + [0, 0, 15 * k]]); b0, b1 = key(B + [0, 0, 15 * k]), key(B + [0, 0, 15 * (k + f)]); lo, hi, last = np.full(3, 10**6), np.full(3, -10**6), 0
    while T < away + 20 * k + 600:
        e = M2.run(e, 1, 200000); T += 1; E = key(e); x = E - (b0 if b0 <= E else b1 if b1 <= E else set())
        for c in fl(T):
            c = key(c); x -= c if c <= E else set()
        if x:
            a = np.array(list(x)); lo, hi, last = np.minimum(lo, a.min(0)), np.maximum(hi, a.max(0)), T
    assert M2.same(e, B + [0, 0, 15 * (k + f)]); return lo - [0, 0, 15 * k], hi - [0, 0, 15 * k], int(last - away - 20 * k)


if __name__ == "__main__":
    o = sys.argv[1]; R.init(o); d = json.load(open(K.OUT)); GB = json.load(open(BOXES)); allok = True
    span, ext, side = 0, [], []; along = {dv: [(int(c.min()), int(c.max())) for t in range(P) for c in [SH[dv].at(t)[:, R.ax(dv)]]] for dv in SH}      # 宇宙船の、進む向きに沿ったセルの範囲（20 世代ぶん。あとは 20 世代ごとに 15 マス進む）
    def reach(dv, t):
        q, r = divmod(t, P); return [x + 15 * q * int(np.sum(dv)) for x in along[dv][r]]
    for i, r in enumerate(d["kinds"]):
        ok, q, box = d["result"][str(i)]
        if not ok or box is None:
            continue
        A, B = K.base(r); lo, hi = np.array(box); ia, ib = R.ax(A[0]), R.ax(B[0]); g0, g1 = np.array(GB[str(i)]); ext.append((g0[ia] - B[2][ia], g1[ia] - B[2][ia], g0[ib] - A[2][ib], g1[ib] - A[2][ib])); ic = 3 - ia - ib; side += [(g0[ic] - x[2][ic], g1[ic] - x[2][ic]) for x in (A, B)]
        iv = []                                                             # 列ごとに、枠 0 の宇宙船のセルが箱に近い（座標の差が 3 以下の）時刻の、初めと終わり
        for dv, ta, qa in (A, B):
            a = R.ax(dv); T = [t for t in range(-600, 600) for x in [reach(dv, t - ta)] if x[0] + qa[a] <= hi[a] + 3 and x[1] + qa[a] >= lo[a] - 3]; assert T and T[0] > -600 and T[-1] < 599; iv.append((T[0], T[-1]))
        for t0 in range(GP):                                                # 静かな時の位相は種類で違うので、48 通りすべてで調べる
            sl = [s for u, v in iv for s in range(-14, 15) if u + GP * s <= t0 + GP and v + GP * s >= t0]; span = max(span, max(sl) - min(sl) + 1)
    e = np.array(ext); ok = span <= LIMIT["枠"]; allok &= ok; print("1. 48 世代に箱へ近づく枠は、続く", span, "枠の中", "★" if ok else "超える")
    need = max(e[:, 3].max(), e[:, 1].max()) - min(e[:, 2].min(), e[:, 0].min()) + 3; print("2. 広げた箱の広がり：消す列に沿って", e[:, 0].min(), "〜", e[:, 1].max(), "、消される列に沿って", e[:, 2].min(), "〜", e[:, 3].max(), "→ 同じ列の衝突は", need, "マス離せばよい", "★" if need <= LIMIT["衝突の間"] else "超える"); allok &= bool(need <= LIMIT["衝突の間"])
    w = np.array(side); w = (int(w[:, 0].min()), int(w[:, 1].max())); ok = w[0] >= LIMIT["横"][0] and w[1] <= LIMIT["横"][1]; allok &= ok; print("   2 本に直角な向きには、それぞれの列の高さから", w, "★" if ok else "超える")
    h = max(max(abs(v) for a, v in enumerate(k[1:4]) if a not in (R.ax(da), R.ax(db))) for (da, db), T in K.table(d["kinds"]).items() for k, (i, _) in T.items() if d["result"][str(i)][0]); ok = h <= LIMIT["高さの差"]; allok &= ok; print("   当たる 2 本の高さの差は、最大", h, "★" if ok else "超える")
    L, inp, own, pat = module(o)
    for op, nm in ((1, "+"), (-1, "-")):
        S, _ = L.ships((op,), 0, 160, 144); t = [(L.ln[l, c][0] + GP * s - L.ln[l, c][1][2] * P / 15) / GP + OPW for l in (0, 1) for s, c in S[l] if c is not None]; v = [x + OPW for y in pat[nm].values() for x in y]
        print("3. 操作", nm, "空ける枠", min(v), "〜", max(v), "、静物へ向かう", len(t), "隻が高さ 0 を通る時刻（枠）", round(min(t), 1), "〜", round(max(t), 1), "★" if (ok := LIMIT["枠の範囲"][nm][0] <= min(v) and max(v) <= LIMIT["枠の範囲"][nm][1] and LIMIT["通る"][nm][0] <= min(t) and max(t) <= LIMIT["通る"][nm][1]) else "超える"); allok &= bool(ok)
    for f, k in ((1, 0), (1, 2), (-1, 1), (-1, 3)):                         # 静物のまわりの反応。数を変えても、箱も長さも同じはず
        lo, hi, w = reaction(L, f, k); ok = (lo >= LIMIT["反応"][0]).all() and (hi <= LIMIT["反応"][1]).all() and w <= LIMIT["終わり"]; allok &= bool(ok); print("4. 反応の箱", "+1" if f > 0 else "-1", "数", k, "静物の場所から", lo.tolist(), "〜", hi.tolist(), "、最後の宇宙船が高さ 0 を通ってから、静物までの 20h 世代と", w, "世代で終わる", "★" if ok else "超える")
    lo, hi = np.array(LIMIT["反応"][0]), np.array(LIMIT["反応"][1]); hi[2] = 10**8      # -1 は数が 1 以上のときだけなので、箱の下の端は、どの数でも -31 より上
    for n, l in {**inp, **own}.items():
        if n not in ("T", "L0", "L1"):
            a, b = prism(l); g = int(np.maximum(lo - b, a - hi).max()); allok &= g >= 3; print("   反応（上は限りなく）と", n, "の通り道の距離", g, "★" if g >= 3 else "近い")
    lo, hi = prism(inp["T"])
    for n in ("W0", "W1", "W2", "A0", "A1"):
        a, b = prism(inp[n]); g = int(np.maximum(lo - b, a - hi).max()); allok &= g >= 3; print("   判定の列と", n, "の通り道の距離", g, "★" if g >= 3 else "近い")
    def window(gaps, tail):                                                 # logic36_module_proof.py の first と end と同じ式。コマの 0 枠目を 0 とする
        far = {n: 160 if n in ("T", "A0", "A1") else 60 + abs(int(q[R.ax(v)])) for n, (v, _, q) in inp.items()}; return min(int(inp[n][1] + GP * min(g) - far[n] / .75) for n, g in gaps.items()), max(int(inp[n][1] + GP * max(g)) for n, g in gaps.items()) + tail
    w = {s: window({n: [x + OPW for x in v] for n, v in pat[s].items() if v}, 3600) for s in "+-"}; w["T"] = window({"T": [0]}, 1500 - GP); q = LIMIT["静か"]; ok = max(w["+"][1], w["-"][1]) <= q["op"] and min(w["+"][0], w["-"][0]) >= q["始まり"] and w["T"][0] >= q["判定の始まり"] and w["T"][1] <= q["判定"]; allok &= ok
    print("5. コマの始まりから、違う枠が入り始める時刻と、静かな状態に戻った時刻：+1", w["+"], "-1（数 1 では、静物まで昇る 20 世代を足す）", w["-"], "、判定（戻るのは、次のコマの始まりから）", w["T"], "★" if ok else "超える")
    dv, ta, qa = inp["T"]; bl = np.array(L.D["block"], np.int64); e, n = bl.copy(), 0       # 6. 数 0 の静物に判定の宇宙船が続けて当たっても、静物の 4 セルは毎世代そのまま（止まったあと、答えを読む時のため）
    for s in range(12):
        e = np.concatenate([e, SH[dv].at(-160) + qa])
        for _ in range(GP):
            e = M2.run(e, 1, 200000); n += {tuple(x) for x in bl.tolist()} <= {tuple(x) for x in e.tolist()}
    ok = n == 12 * GP; allok &= ok; print("6. 判定の宇宙船が 12 隻続けて来る間、数 0 の静物の 4 セルが生きている世代", n, "/", 12 * GP, "★" if ok else "変わる")
    gap = min(int((SH[d].at(t + GP) @ V(*d)).min() - (SH[d].at(t) @ V(*d)).max()) for d in SH for t in range(P)); f = {d: [int((SH[d].at(t) @ V(*d)).max()) for t in range(2 * P)] for d in SH}; back = max(v[a] - v[c] for v in f.values() for a in range(P) for c in range(a, 2 * P)); ok = gap >= 3 and back == 0; allok &= ok      # 7. 貼り合わせ（補題 1 の 2）で使う、宇宙船の形
    print("7. 同じ列の続く 2 隻の、進む向きの座標の差は", gap, "以上、宇宙船の前の端の戻り", back, "★" if ok else "超える"); A = {**inp, **own}; far = {}
    for n, (d, t, qn) in inp.items():                                       # 8. 入り口の列と判定の列が、同じカウンターのほかの列や乱れの箱に 3 マス未満に近づく所。列の決めた点から、進む向きに測る
        a, b = prism(inp[n]); i = R.ax(d); sg = int(np.sum(d)); v = []
        for c, e in [prism(A[m]) for m in A if m != n] + splash(o):
            if np.maximum(c - b, a - e).max() < 3:
                v += [(int(x) - int(qn[i])) * sg for x in (max(a[i], c[i]) - 3, min(b[i], e[i]) + 3)]
        far[n] = (min(v), max(v))
    ok = min(v[0] for v in far.values()) >= -150 and far["T"][1] <= 150; allok &= ok; print("8. 入り口と判定の列が、カウンターの中のものに近づく範囲（マス）", far, "★" if ok else "超える")
    last = {}                                                               # 9. 出口（logic36_module_proof.py の EXIT）は、どの列でも、部品のほかの列や乱れの箱より先にあるか
    for n, (d, t, qn) in A.items():
        if n[0] != "L":
            a, b = prism(A[n]); i = R.ax(d); sg = int(np.sum(d)); last[n] = max((int(x) - int(qn[i])) * sg for c, e in [prism(A[m]) for m in A if m != n] + splash(o) if np.maximum(c - b, a - e).max() < 3 for x in (max(a[i], c[i]) - 3, min(b[i], e[i]) + 3))
    ok = all(v + 25 <= EXIT.get(n, EXIT["K"]) for n, v in last.items()) and all(far[n][0] - 25 >= v for n, v in ENTRY.items())
    rear = {}                                                               # K と L の銃の後ろの線も、部品のほかの列や乱れの箱より手前にあるか（すぐ隣に並ぶ L0 と L1 どうしは除く。後ろ向きの 2 列の間は logic36_module_proof.py が見る）
    for n, v in tails(L, own).items():
        d, t, qn = A[n]; a, b = prism(A[n]); i = R.ax(d); sg = int(np.sum(d)); rear[n] = (v, min((int(x) - int(qn[i])) * sg for c, e in [prism(A[m]) for m in A if m != n and {m, n} != {"L0", "L1"}] + splash(o) if np.maximum(c - b, a - e).max() < 3 for x in (max(a[i], c[i]) - 3, min(b[i], e[i]) + 3)))
    ok &= all(x - 25 >= v for v, x in rear.values()); allok &= ok; print("9. 銃の後ろの（線、部品のほかのものに近づく、いちばん手前の所）", rear); print("9. 部品のほかのものに 3 マス未満に近づく、いちばん先の所（マス）", last, "★ 線はその 25 マス以上先、手前側の線は 25 マス以上手前" if ok else "超える")
    print("★ 合格" if allok else "不合格")
