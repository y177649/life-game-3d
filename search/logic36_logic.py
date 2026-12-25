"""3,6/5：logic36_compile.py の置き方を、枠ごとの宇宙船の有無として動かし、命令表どおりに数が変わるかを確かめる。
衝突は「消す側の宇宙船があれば、消される側の同じ番号の宇宙船が消える。消す側は残る」。時刻の順に 1 つずつ処理する。
カウンター：入り口 5 本の空きの枠が、+1 か -1 の型とぴったり同じか、空きがないかのどちらかだけを許す。0 の判定の宇宙船は、数 0 なら消える。
usage: python -X utf8 logic36_logic.py 置き方.pkl はじめの数,… コマの数"""
import gzip
import json
import pickle
import sys

import numba as nb
import numpy as np

from logic36 import GP, P

OPW, CLEAR = 140, 90                                                       # ±1 を始める枠（コマの中）、±1 にかかる枠の数の上限
INS = ("A0", "A1", "W0", "W1", "W2")


@nb.njit(cache=True)
def go(ev, alive, lo, cnt, tline, hit):
    """ev：時刻の順の (消す列, 消される列, 枠, 枠のずれ)。消す列が -1 なら 0 の判定"""
    n = alive.shape[1]
    for i in range(len(ev)):
        a, b, s, m = ev[i]
        if a >= 0:
            j = s - m - lo
            if 0 <= j < n and alive[a, j]:
                alive[b, s - lo] = False
        elif a == -1:
            hit[b, s - lo] = alive[tline[b], s - lo]                        # 判定の宇宙船が、静物の 0 の位置に来た
            if cnt[b] == 0:
                alive[tline[b], s - lo] = False


def read_layout(p):
    """置き方を読む：logic36_compile.py の .pkl か、runs/ に保存した .json.gz"""
    if p.endswith(".pkl"):
        return pickle.load(open(p, "rb"))
    D = json.load(gzip.open(p)); D["L"] = {k: (tuple(l[0]), l[1], np.array(l[2], dtype=np.int64)) for k, l in D["L"].items()}; D["kill"] = [tuple(x) for x in D["kill"]]; D["base"] = {int(k): v for k, v in D["base"].items()}; D["prog"] = [tuple(i) for i in D["prog"]]; return D


def phases(D):
    """計算する枠（コマの中の番号 φ）。どの衝突も枠を N の倍数しかずらさないので、φ の違う枠どうしは、カウンターを通してしか関わらない。
    型に出てくる φ と、出てこない φ の代表（コマの初め・終わり・±1 の前後）だけでよい"""
    assert all(m % D["N"] == 0 for *_, m in D["kill"]); N = D["N"]
    return np.array(sorted({0, 1, OPW - 1, OPW + CLEAR, N // 2, N - 1} | {OPW + s for p in D["pat"].values() for v in p.values() for s in v}), np.int64)      # int64 と書く：Windows の NumPy 1 の既定は 32 ビットで、2^31 世代を超えると桁があふれる


def simulate(D, start, F, until=None):
    """start：はじめの数を、カウンターの番号の小さい順に並べたもの。終わりの数も同じ順。until：この時刻までに起きた衝突だけを処理して、(列の番号, 枠の一覧, 宇宙船の有無) を返す。枠の番号は、詰めた番号（コマ × K + φ の順番）で持つ。時刻は本当の枠から出す"""
    N0, L, regs = D["N"], D["L"], sorted(D["regs"]); PH = phases(D); N = len(PH); real = lambda i: N0 * np.floor_divide(i, N) + PH[np.mod(i, N)]; pos = {int(v): i for i, v in enumerate(PH)}; nm = list(L); ix = {n: i for i, n in enumerate(nm)}; lo, hi = -3 * N, N * F; alive = np.ones((len(nm), hi - lo), bool); S = np.arange(lo, hi, dtype=np.int64); f0 = {"+": 1, "-": -1}
    for n in nm:                                                            # 型の輪は、前からずっと型を持っている（1 周目だけ直接入れる）
        if n[0] == "R" and n[1] != "'":
            alive[ix[n], :N] = np.isin(PH, np.array(D["pat"][n[-1]][n[1:-1]]) + OPW)
    alive[ix["START"], (S < 0) | (S >= N)] = False                           # 始めの合図は、コマ 0 の N 隻だけ。これが U0 を消して 0 番の命令を始める
    E = []
    for a, ka, b, kb, m in D["kill"]:
        t = L[b][1] + GP * real(S) + P * kb; E.append(np.c_[t, np.full(len(S), ix[a]), np.full(len(S), ix[b]), S, np.full(len(S), m // N0 * N)])
    tl = np.array([ix[f"T.{r}"] for r in regs])
    for i, r in enumerate(regs):
        E.append(np.c_[L[f"T.{r}"][1] + GP * real(S) + P * 3, np.full(len(S), -1), np.full(len(S), i), S, np.zeros(len(S), int)])
    E = np.concatenate(E); E = E[np.argsort(E[:, 0], kind="stable")]; cnt = np.array(start, np.int64)
    # ±1 は、入り口の空きの枠がそろってから数を変える。入り口は上流で決まるので、1 コマずつ進めて調べる
    log, ops, p, hit = [], [], 0, np.zeros((len(tl), hi - lo), bool); pend = []

    def run(upto):
        nonlocal p
        q = int(np.searchsorted(E[:, 0], upto)); go(E[p:q, 1:], alive, lo, cnt, tl, hit); p = q
    for f in range(-2, F):
        for i, r in enumerate(regs):
            pend.append((L[f"T.{r}"][1] + GP * (N0 * f + OPW + CLEAR + 30), i, r, f))   # コマ f の ±1 が終わる時刻
    for r in regs:                                                          # この時刻には、入り口の列を消す衝突がコマ f の型の分まで済んでいる
        assert all(kb < 0 for a, ka, b, kb, m in D["kill"] if b[-len(r_ := f".{r}"):] == r_ and b[0] in "TAW")
    for t, i, r, f in sorted(pend):
        if until is not None and t > until:
            break
        run(t); a, b = N * f - lo, N * (f + 1) - lo; gap = {n: tuple(np.flatnonzero(~alive[ix[f"{n}.{r}"], a:b]).tolist()) for n in INS}
        op = [o for o, pt in D["pat"].items() if all(gap[n] == tuple(sorted(pos[x + OPW] for x in pt[n])) for n in INS)] if any(gap.values()) else [""]
        if len(op) != 1:
            raise RuntimeError(f"コマ {f} カウンター {r}：型と違う空き {({n: g[:6] for n, g in gap.items()})}")
        if op[0]:
            ops.append((i, r, f))
            cnt[i] += f0[op[0]]
            if cnt[i] < 0:
                raise RuntimeError("数が負")
        st = [j for j in range(len(D["prog"])) if not alive[ix[f"U{j}"], a:b].any()]; part = [j for j in range(len(D["prog"])) if 0 < (~alive[ix[f"U{j}"], a:b]).sum() < N]
        log.append((f, r, op[0], cnt.tolist(), st, part))
    if until is not None:
        run(until); return ix, np.array([real(j) for j in S]), alive
    run(1 << 60)
    for i, r, f in ops:                                                     # ±1 をしているコマには、判定の宇宙船が 1 隻も来ない
        if hit[i, N * f - lo:N * (f + 1) - lo].any():
            raise RuntimeError(f"コマ {f}：±1 と 0 の判定が重なる")
    for i, r in enumerate(regs):
        h = hit[i, 2 * N:].reshape(-1, N); assert (h.all(1) | ~h.any(1)).all(), "判定の信号が 1 コマの中でそろっていない"
    return cnt.tolist(), log


def reference(prog, start, steps):
    c, j, out = list(start), 0, []
    for _ in range(steps):
        if j == "H":
            break
        i = prog[j]; out.append(j)
        if i[0] == "inc":
            c[i[1]] += 1; j = i[2]
        elif c[i[1]] == 0:
            j = i[2]
        else:
            c[i[1]] -= 1; j = i[3]
    return c, out, j


RELAY = lambda n: n[0] in "rgIJ"                                             # 中継と引き込み口の列


def spot(D, n, o):
    """列 n の上の、列 o とまじわる場所（列 n の決めた点から、進む向きに 15 マス = 1 目盛りで測る）。配置に書いた ka・kb ではなく、列の位置から計算する"""
    d, _, q = D["L"][n]; i = next(j for j in range(3) if d[j]); return (int(D["L"][o][2][i]) - int(q[i])) * int(d[i]) / 15


def wiring(D):
    """配線の書き方の検査（論理式に戻す前に行う）：配置の項目が決まったものだけか。命令表が正しい形で、カウンターの番号が重ならない整数か。時刻・位置・衝突の場所・枠のずれが整数か（大きさの上限はない）。
    中継は、ちょうど 1 本に消され、どこかの列を消し、たどると中継でない列に着くか（輪がないか）。カウンターの中の列 K・L は、衝突の表に出ないか"""
    bad = [("余分な項目", k) for k in set(D) - {"L", "kill", "N", "prog", "base", "pat", "regs", "ev"}]; whole = lambda v: all(isinstance(x, (int, np.integer)) and not isinstance(x, bool) for x in np.ravel(np.asarray(v, dtype=object)))
    bad += [] if whole(D["N"]) and D["N"] > 0 else [("整数でない値", "N")]
    bad += [("整数でない値", n) for n, (d, t, q) in D["L"].items() if not (whole(t) and whole(q) and whole(d) and sorted(abs(int(x)) for x in d) == [0, 0, 1])] + [("整数でない値", k[0], k[2]) for k in D["kill"] if len(k) != 5 or not whole(k[1::2] + k[4:])] + [("整数でない値", r) for r, (Q, t) in D["base"].items() if not (whole(Q) and whole(t))]
    to = lambda x: x == "H" or whole(x) and 0 <= x < len(D["prog"]); n = len(D["regs"])
    if not (whole(D["regs"]) and len({int(r) for r in D["regs"]}) == n and all(whole(r) for r in D["base"]) and n > 0):      # 番号が 1 と "1" のように、列の名前では区別できないものを通さない
        bad.append(("カウンターの番号", list(D["regs"]), list(D["base"])))
    bad += [] if D["prog"] else [("命令表", "空")]
    bad += [("命令表", j, i) for j, i in enumerate(D["prog"]) if not (len(i) == {"inc": 3, "dec": 4}.get(i[0]) and whole(i[1]) and all(to(x) for x in i[2:]))]
    if bad:
        return bad
    if max(abs(int(x)) for v in [k[1::2] + k[4:] for k in D["kill"]] + [l[1:] for l in D["L"].values()] + list(D["base"].values()) for y in v for x in np.ravel(y)) > 10 ** 15:
        raise OverflowError("この実装（64 ビットの整数）では判定できない大きさ。不合格という意味ではない")
    bad += [("列のない衝突", k[0], k[2]) for k in D["kill"] if k[0] not in D["L"] or k[2] not in D["L"]] + [("枠のずれがコマの倍数でない", k[0], k[2]) for k in D["kill"] if k[4] % D["N"]]
    bad += [("カウンターの中の列の衝突", k[0], k[2]) for k in D["kill"] if any(n[0] in "LK" and "." in n for n in (k[0], k[2]))]; by, src = {}, {k[0] for k in D["kill"]}
    for k in D["kill"]:
        by.setdefault(k[2], []).append(k[0])
    for n in filter(RELAY, D["L"]):
        x, seen = n, set()
        while RELAY(x) and x not in seen and len(by.get(x, [])) == 1:
            seen.add(x); x = by[x][0]
        if RELAY(x):
            bad.append(("中継の元", n))
        if n not in src:
            bad.append(("どこにもつながらない中継", n))
    return bad


def equations(D):
    """配線を論理式に戻す。列 b の値（コマ f）= どの消す列 a のコマ f - 遅れ も「なし」であること（NOR）。
    名前が r・g・I・J で始まる列（中継と引き込み口）は 1 本だけに消される否定なので、たどって消す。
    返り値：{列: {(元の列, 否定の回数の偶奇, 遅れ)}}：偶奇 0 なら「元の列がある」と消え、1 なら「元の列がない」と消える"""
    K = {}
    for a, ka, b, kb, m in D["kill"]:
        assert m % D["N"] == 0; K.setdefault(b, []).append((a, m // D["N"]))
    relay = RELAY

    def trace(a, w, inv):
        while relay(a):
            assert len(K[a]) == 1, a; a, x = K[a][0]; w += x; inv ^= 1
        return a, inv, w
    return {b: {trace(a, w, 0) for a, w in v} for b, v in K.items() if not relay(b)}


def design(D):
    """命令表から決まる、あるべき論理式（logic36_compile.py のはじめの説明）"""
    E = {}; add = lambda b, a, w=0, inv=0: E.setdefault(b, set()).add((a, inv, w)); INS_ = ("A0", "A1", "W0", "W1", "W2"); regs, prog, pat = D["regs"], D["prog"], D["pat"]
    for r in regs:
        add(f"T.{r}", f"NT{r}"); add(f"NQ{r}", f"T.{r}")
        for l in INS_:
            add(f"{l}.{r}", f"X{l}.{r}"); add(f"X{l}.{r}", f"NSEL{r}"); add(f"X{l}.{r}", f"NC{l}")
    for s in {"+" if i[0] == "inc" else "-" for i in prog}:
        for l in INS_:
            if pat[s][l]:
                add(f"R'{l}{s}", f"R{l}{s}"); add(f"R{l}{s}", f"R'{l}{s}", 1); add(f"D{l}{s}", f"R'{l}{s}"); add(f"D{l}{s}", f"NOP{s}"); add(f"NC{l}", f"D{l}{s}")
    add("U0", "START")
    for j, i in enumerate(prog):
        add(f"S{j}", f"U{j}"); r = i[1]
        if i[0] == "inc":
            add(f"NSEL{r}", f"S{j}"); add("NOP+", f"S{j}"); i[2] != "H" and add(f"U{i[2]}", f"S{j}", 1)
        else:
            add(f"NT{r}", f"S{j}"); add(f"V{j}", f"U{j}"); add(f"V{j}", f"NQ{r}"); add(f"Z{j}", f"U{j}"); add(f"Z{j}", f"T.{r}"); add(f"NSEL{r}", f"V{j}", 1); add("NOP-", f"V{j}", 1)
            i[3] != "H" and add(f"U{i[3]}", f"V{j}", 2); i[2] != "H" and add(f"U{i[2]}", f"Z{j}", 1)
    return E


def netlist(D):
    """配線の論理式が設計と同じか。列の名前に、設計にないものや、足りないものがないか。どの列でも、消される場所がすべて、ほかの列を消す場所より手前か"""
    if wiring(D):
        return wiring(D)
    E, W = equations(D), design(D); part = lambda n: "." in n and (n[0] in "LK" or n.split(".")[0] in INS + ("T",)); names = set(W) | {a for v in W.values() for a, _, _ in v}      # 部品の列（part）の過不足は logic36_layout_proof.py が見る
    bad = [("設計にない列", n) for n in D["L"] if not RELAY(n) and not part(n) and n not in names] + [("ない列", n) for n in names if n not in D["L"]] + [(n, E.get(n), W.get(n)) for n in set(E) | set(W) if E.get(n) != W.get(n)]; kb, ka = {}, {}
    for a, _, b, _, m in D["kill"]:
        ka.setdefault(a, []).append(spot(D, a, b)); kb.setdefault(b, []).append(spot(D, b, a))
    bad += [("順番", n) for n in ka if n in kb and max(kb[n]) >= min(ka[n])]
    bad += [("判定の前後", n) for n in ka if n[:2] == "T." and min(ka[n]) < 17] + [("入り口", n) for n in kb if n.split(".")[0] in INS + ("T",) and max(kb[n]) > -17]; return bad


def halt_wait(D):
    """止まった合図のあと、始まった ±1 が全部、高さ 0 を通り過ぎるまで待つ世代の数（答えの読み方。はじめの数によらない）。
    合図の時刻は、止まる命令の列の、最後に消される場所を枠 0 の宇宙船が通る時刻で測る（本当に見る場所はそれより先なので、待つ時間は余る）。
    命令の始まるコマを 0 とすると、±1 のコマは、+1 の命令なら 0、-1 なら 1。ほかのカウンターの ±1 は、前の命令のものなので -1 以前"""
    F, r = D["N"] * GP, 0
    for j, i in enumerate(D["prog"]):
        for n, to, f in [(f"S{j}", i[2], 0)] if i[0] == "inc" else [(f"Z{j}", i[2], None), (f"V{j}", i[3], 1)]:
            if to == "H":
                t = D["L"][n][1] + P * max(spot(D, n, a) for a, ka, b, kb, m in D["kill"] if b == n); r = max([r] + [b[1] + GP * 209.5 + F * (f if q == i[1] and f is not None else -1) - t for q, b in D["base"].items()])
    return int(np.ceil(r))


def trace_of(log):
    """記録から、実行された命令の列を取り出す：コマの順の (操作, カウンター)"""
    return [(x[2], x[1]) for x in sorted(log, key=lambda x: x[0]) if x[2]]


if __name__ == "__main__":
    D = read_layout(sys.argv[1]); st = [int(x) for x in sys.argv[2].split(",")]; c, log = simulate(D, st, int(sys.argv[3]))
    for x in log:
        if x[2] or x[4] or x[5]:
            print("コマ", x[0], "カウンター", x[1], "操作", x[2] or "なし", "数", x[3], "状態", x[4], "途中の状態" if x[5] else "", x[5] or "")
    c2, ops, j, n = dict(zip(sorted(D["regs"]), st)), [], 0, 0
    while j != "H" and len(ops) < len(trace_of(log)):                       # 命令表のほうの ±1 の列
        i = D["prog"][j]; r = i[1]
        if i[0] == "inc":
            c2[r] += 1; ops.append(("+", r)); j = i[2]
        elif c2[r]:
            c2[r] -= 1; ops.append(("-", r)); j = i[3]
        else:
            j = i[2]
        n += 1
    print("±1 の回数", len(ops), "命令", n, "数", c, c2, "★ 一致" if ops == trace_of(log) and c == c2 else "違う"); b = netlist(D); print("配線の論理式", "★ 設計と同じ" if not b else f"違う {b[:5]}", "列", len(D["L"]))
