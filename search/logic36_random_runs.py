"""3,6/5：無作為に作った命令表の機械を、配線し、はじめの形からセルの計算（logic36_events.py、近似なし）で動かして、命令表をそのまま実行した結果と比べる。
命令表は logic36_fuzz.random_machine（命令 2〜6 個、カウンター 1〜3 個）。はじめの数は 0〜3。選び方：
  止まる機械：2 種類以上の命令を通り、±1 が 1 回以上あり、使うコマが 3〜14 のもの。止まらない機械：12 命令のあいだに 2 種類以上を通るもの（最初の 10 コマだけ動かし、止まった合図が出ないことを見る）
比べるもの：数の移りかわりの順序と値、半コマごとに全部の宇宙船（論理の計算の予想と 1 隻ずつ）、1 コマごとに変化のあった 6 か所のまわりの全部のセル（Board）、止まった合図の列（止まるときだけ、止まる列の 15 枠の全部に宇宙船がいる）
usage: python -X utf8 logic36_random_runs.py 種 秒 記録.json [止まらない機械の割合]   秒を過ぎたら、新しい機械を始めない。配線できなかったものも記録に残す
       python -X utf8 logic36_random_runs.py もう一度 前の出力.json 新しい出力.json   不合格だけをやり直す
       python -X utf8 logic36_random_runs.py まとめ 記録.json 出力.json …   いくつかの出力を 1 つの記録にまとめて、合計を出す"""
import json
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
from logic36_fuzz import DIR, random_machine, setup, wire
from logic36_layout_proof import check, settle
from logic36_logic import halt_wait, netlist, reference
from logic36_u22 import audit


def track(prog, n0, steps):
    """命令表をそのまま実行する：(数の移りかわり, 通った命令, 使うコマの数, 止まったか)"""
    c, tr, j = reference(prog, n0, steps); m = list(n0); out = [list(m)]; k = 0
    for i in tr:
        q = prog[i]; w = q[0] == "inc" or m[q[1]] > 0; k += 2 if q[0] == "dec" and w else 1
        if w:
            m[q[1]] += 1 if q[0] == "inc" else -1; out.append(list(m))
    return out, tr, k, j == "H"


def reachable(p):
    """0 番から届かない命令を除いて、番号とカウンターを詰める（証明の手順と同じ。動きは変わらない）"""
    s, q = {0}, [0]
    for j in q:
        for x in p[j][2:]:
            if x != "H" and x not in s:
                s.add(x); q.append(x)
    k = sorted(s); u = sorted({p[j][1] for j in k}); return [(p[j][0], u.index(p[j][1]), *["H" if x == "H" else k.index(x) for x in p[j][2:]]) for j in k]


def pick(rng, stop):
    while True:
        p = reachable(random_machine(rng)); n0 = rng.integers(0, 4, len({i[1] for i in p})).tolist(); w, tr, k, h = track(p, n0, 12 if not stop else 200)
        if h == stop and len(set(tr)) >= 2 and len(w) > 1 and (not stop or 3 <= k <= 14):
            return p, n0


def run(D, n0, stop, seed, log):
    D = settle(D); F = D["N"] * GP; _, _, G = check(DIR, D); b, x, T0, cells = start_rows(DIR, D, n0); E = Events(x, b); N = Count(E, D, np.array(module(DIR)[0].D["block"], np.int64)); H = halts(D); E.run(0); h0 = {q: signal(E, D, q, T0) for q in H}; rng = np.random.default_rng(seed)
    want, tr, k, _ = track(D["prog"], n0, 10**4 if stop else 12); wait = halt_wait(D) if stop else 0; last = k + 3 + int(np.ceil(wait / F)) if stop else 10; au = [0, 0]; tot = 0; seen = []; empty = all(v[1] == 0 for v in h0.values())
    for f in range(1, 2 * last + 1):
        N.run((f * F // 2 - T0) // E.n); E.prune(); bad, m = compare(E, D, n0, f // 2 + 4, T0, G); assert not bad, ("論理の予想と違う", f / 2, bad[:4]); tot += m
        h = {q: signal(E, D, q, T0) for q in H}
        if any(v[1] for v in h.values()) and not seen:
            seen = [E.done * E.n, h]
        if f % 2 == 0:
            au = [a + c for a, c in zip(au, audit(E, rng))]
    c = [v for _, v in N.hist]; ok = empty and (c == want and bool(seen) and all(v[1] in (0, v[0]) for v in seen[1].values()) and sum(v[1] > 0 for v in seen[1].values()) == 1 if stop else c == want[:len(c)] and len(c) > 1 and not seen)
    return dict(ok=bool(ok), start_cells=cells, T0=T0, gens=E.done * E.n, counts=N.hist, expected=want[-1] if stop else None, operations=len(c) - 1, instructions=len(tr), kinds=len(set(tr)), halt_wait=int(wait), halt=seen, halt_at_start=h0, compared=tot, local_board_checks=au[0], local_board_cells=au[1])


def merge(out, files):
    """出力を 1 つにまとめる。終わりの数は、保存した数の移りかわりから、命令表をそのまま実行したものともう 1 度比べる"""
    e = [x for p in files for x in json.load(open(p))]; assert len({(x["seed"], x["number"]) for x in e}) == len(e)
    for x in e:
        if x["ok"]:
            w, tr, _, h = track([tuple(q) for q in x["prog"]], x["start"], 10**4 if x["halts"] else 12); c = [v for _, v in x["counts"]]; assert h == x["halts"] and (c == w and c[-1] == x["expected"] if h else c == w[:len(c)])
    g = [x for x in e if x["ok"]]; S = lambda k: sum(x[k] for x in g)
    t = dict(machines=len(e), passed=len(g), failed=sum(x["ok"] is False for x in e), not_wired=sum(x["ok"] is None for x in e), halting=sum(x["halts"] for x in g), operations=S("operations"), compared=S("compared"), local_board_checks=S("local_board_checks"), local_board_cells=S("local_board_cells"), start_cells=[min(x["start_cells"] for x in g), max(x["start_cells"] for x in g)], gens=max(x["gens"] for x in g), instructions=sorted({len(x["prog"]) for x in g}), rewired=sum(bool(x["rejected"]) for x in g))
    json.dump(dict(total=t, program="logic36_random_runs.py", machines=e), open(out, "w")); return t


def one(seed, i, p, n0, stop):
    """1 台を配線して動かす。i は 1 からの番号"""
    e = dict(seed=seed, number=i - 1, prog=p, start=n0, halts=bool(stop), rejected=[]); t = time.time()
    for N_, z in ((4800, 0), (4800, 1), (9600, 0), (9600, 1)):                # 配線できないか、間隔の検査に落ちたら、種とコマの長さを変える。落ちた理由は残す
        D, bad, _, _ = wire([tuple(q) for q in p], N_, 1000 * seed + i + 500 * z, 60 + 10 * len(p)); why = check(DIR, D)[0] if D is not None else []
        if D is not None and not why:
            break
        e["rejected"].append([N_, "配線" if D is None else "間隔", str((bad or why)[:3])[:400]]); D = None
    if D is None:
        e.update(ok=None, wired=False, reason=str(bad[:1]))
    else:
        e.update(wired=True, N=N_, lines=len(D["L"]), collisions=len(D["kill"]), spacing=not check(DIR, D)[0], formulas=not netlist(D))
        try:
            e.update(run(D, n0, stop, seed, print))
        except (AssertionError, NotImplementedError, LookupError, RuntimeError) as x:
            e.update(ok=False, error=f"{type(x).__name__}: {str(x)[:300]}")
        e["ok"] = bool(e["ok"] and e["spacing"] and e["formulas"])
    e["seconds"] = round(time.time() - t, 1); print(i, "★ 合格" if e["ok"] else "配線できず" if e["ok"] is None else "不合格 " + e.get("error", ""), "止まる" if stop else "止まらない", p, n0, "→", e.get("expected"), "増減", e.get("operations"), "セル", e.get("start_cells"), "照合", e.get("compared"), e["seconds"], "秒", "やり直し", e["rejected"], flush=True); return e


def dump(res, out):
    json.dump(res, open(out, "w"), default=lambda v: v.item() if hasattr(v, "item") else str(v))


if __name__ == "__main__":
    if sys.argv[1] == "まとめ":
        print(merge(sys.argv[2], sys.argv[3:])); sys.exit()
    fullspeed.on(); setup(); R.init(DIR)
    if sys.argv[1] == "もう一度":                                             # 出力の中の不合格だけを、同じ命令表・はじめの数・種でやり直す。前の不合格の理由は残す
        res = json.load(open(sys.argv[2])); again = [k for k, e in enumerate(res) if e["ok"] is False]
        for k in again:
            e = res[k]; res[k] = one(e["seed"], e["number"] + 1, e["prog"], e["start"], e["halts"]); res[k]["first_error"] = e.get("error"); dump(res, sys.argv[3])
        print("やり直し", len(again), "不合格", sum(e["ok"] is False for e in res)); sys.exit()
    seed, sec, out = int(sys.argv[1]), float(sys.argv[2]), sys.argv[3]; part = float(sys.argv[4]) if len(sys.argv) > 4 else .25; rng = np.random.default_rng([36, seed]); res = []; t0 = time.time(); i = 0
    while time.time() - t0 < sec:
        stop = rng.random() >= part; p, n0 = pick(rng, stop); i += 1; res.append(one(seed, i, p, n0, stop)); dump(res, out)
    print("終わり", len(res), "合格", sum(e["ok"] is True for e in res), "不合格", sum(e["ok"] is False for e in res), "配線できず", sum(e["ok"] is None for e in res))
