"""3,6/5：カウンター機械の長い計算（万能機械 U22 に、番号 323 のプログラムを動かさせる。約 1,670 億世代）。計算は logic36_events.py（近似なし）で、宇宙船は 1 隻も取り除かない。
logic36_events_run.py との違い：
  - もう使わない記録を捨てて（Events.prune）、メモリが増え続けないようにする。捨てた記録が必要になったら止まる
  - カウンターの数が変わるたびに、命令表をそのまま実行した列の次の 1 つと比べる。違えばすぐ止まる（論理の計算の全体は、コマの数に比例してメモリを使うので、はじめの FIRST コマだけ、宇宙船 1 隻ずつの照合に使う。環境変数 CMP を決めると、そのあとも CMP コマごとに照合する：短い計算用）
  - AUD コマ（環境変数で変えられる。既定は 16）ごとに、変化のあった 6 か所のまわりの全部のセルを、Board の計算と 240 世代比べる
  - SAVE 秒ごとに、途中の形を 出力.A.pkl と 出力.B.pkl へ交互に書く。同じ命令でもう 1 度始めると、新しいほうから続ける
usage: python -X utf8 logic36_events_long.py DIR 置き方 はじめの数,… 記録.json はじめの形.pkl"""
import json
import os
import pickle
import sys
import time

import numpy as np

import fullspeed
import logic36_r110 as R
from logic36 import GP
from logic36_compile import module
from logic36_events import Events
from logic36_events_check import Count
from logic36_events_run import compare, halts, signal, start_rows
from logic36_layout_proof import check, settle
from logic36_logic import read_layout, reference
from logic36_u22 import audit

FIRST, SAVE = 24, 1800; AUD, CMP = (int(os.environ.get(k, v)) for k, v in (("AUD", 16), ("CMP", 0)))


def track(prog, n0, steps=10**7):
    """命令表をそのまま実行したときの、数の移りかわり（はじめを含む）と、実行した命令の数"""
    c, tr, j = reference(prog, n0, steps); assert j == "H", "止まらない"; m = list(n0); out = [list(m)]
    for i in tr:
        q = prog[i]
        if q[0] == "inc" or m[q[1]]:
            m[q[1]] += 1 if q[0] == "inc" else -1; out.append(list(m))
    assert m == c; return out, tr


def load(out):
    """途中の形のうち、新しくて読めるもの"""
    for p in sorted((p for p in (out + ".A.pkl", out + ".B.pkl") if os.path.exists(p)), key=os.path.getmtime, reverse=True):
        try:
            return pickle.load(open(p, "rb")), p
        except (EOFError, pickle.UnpicklingError) as e:
            print("読めない", p, e, flush=True)
    return None, None


if __name__ == "__main__":
    fullspeed.on(); o, path, n, out, sv = sys.argv[1:6]; n0 = [int(x) for x in n.split(",")]; R.init(o); D = settle(read_layout(path)); G = check(o, D); assert not G[0]; G = G[2]; F = D["N"] * GP; H = halts(D); want, tr = track(D["prog"], n0); t = time.time(); print("命令", len(tr), "種類", len(set(tr)), "増減", len(want) - 1, "終わりの数", want[-1], flush=True); S, p = load(out)
    if S is None:
        if os.path.exists(sv):
            b, x, T0, cells = pickle.load(open(sv, "rb"))
        else:
            b, x, T0, cells = start_rows(o, D, n0); pickle.dump((b, x, T0, cells), open(sv, "wb"), 4)
        E = Events(x, b); N = Count(E, D, np.array(module(o)[0].D["block"], np.int64)); del x; S = dict(E=E, N=N, T0=T0, cells=cells, n0=n0, f=0, au=[0, 0], tot=0, seen=[], sec=0., cut=0, rng=np.random.default_rng(1)); E.run(0); S["h0"] = {x: signal(E, D, x, T0) for x in H}; print("はじめ セル", cells, "T0", T0, "止まる列", S["h0"], "用意", round(time.time() - t), "秒", flush=True)
    else:
        E, N = S["E"], S["N"]; assert S["n0"] == n0; print("続きから", p, "コマ", S["f"], flush=True)
    T0 = S["T0"]; t = time.time(); last, k = t, 0
    while not S["seen"] or S["f"] < S["stop"]:
        S["f"] += 1; f = S["f"]; N.run((f * F - T0) // E.n); S["cut"] += E.prune(); c = [v for _, v in N.hist]
        assert c == want[:len(c)], f"命令表と違う：コマ {f} {[(a, b) for a, b in zip(c, want) if a != b][:2]}"
        if f <= FIRST or CMP and f % CMP == 0:
            S["cf"] = S.get("cf", 0) + 1
            bad, m = compare(E, D, n0, f + 4, T0, G); assert not bad, bad[:5]; S["tot"] += m
        if f % AUD == 0:
            S["au"] = [a + b for a, b in zip(S["au"], audit(E, S["rng"]))]
        h = {x: signal(E, D, x, T0) for x in H}
        if any(v[1] for v in h.values()) and not S["seen"]:
            S["seen"] = [E.done * E.n, h]; S["stop"] = f + 4; print("★ 止まった合図", S["seen"], flush=True)
        if f <= 8 or f % 32 == 0 or S["seen"] and f >= S["stop"]:
            s = S["sec"] + time.time() - t; print("コマ", f, "世代", E.done * E.n, "計算", round(s), "秒 変化", E.work, "点", len(E.cur), "組", len(E.out), "増減", len(c) - 1, "/", len(want) - 1, "数", c[-1], "捨てた記録", S["cut"], "Board との比べ", S["au"], "照合", S["tot"], flush=True)
            json.dump(dict(layout=path, start=n0, T0=T0, start_cells=S["cells"], gens=E.done * E.n, frame=f, counts=N.hist, operations=len(c) - 1, expected_operations=len(want) - 1, expected=want[-1], finished=c == want and bool(S["seen"]), instructions=len(tr), kinds=len(set(tr)), compared=S["tot"], compared_times=S.get("cf", min(f, FIRST)), mismatches=0, local_board_checks=S["au"][0], local_board_cells=S["au"][1], halt=S["seen"], halt_at_start=S["h0"], changes=E.work, seconds=round(s, 1), program="logic36_events_long.py + logic36_events.py"), open(out + ".tmp", "w")); os.replace(out + ".tmp", out)
        if time.time() - last > SAVE:
            q = out + (".A.pkl" if k % 2 else ".B.pkl"); k += 1; S["sec"] += time.time() - t; t = time.time(); pickle.dump(S, open(q + ".tmp", "wb"), 4); os.replace(q + ".tmp", q); last = time.time(); print("保存", q, round(last - t, 1), "秒", os.path.getsize(q) >> 20, "MB", flush=True)
    print("★ 終わり", "数", N.hist[-1], "命令表と同じ" if [v for _, v in N.hist] == want else "途中", "合図", S["seen"], flush=True)
