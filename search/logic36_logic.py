"""3,6/5：logic36_compile.py の置き方を、枠ごとの宇宙船の有無として動かし、命令表どおりに数が変わるかを確かめる。
衝突は「消す側の宇宙船があれば、消される側の同じ番号の宇宙船が消える。消す側は残る」。時刻の順に 1 つずつ処理する。
カウンター：入り口 5 本の空きの枠が、+1 か -1 の型とぴったり同じか、空きがないかのどちらかだけを許す。0 の判定の宇宙船は、数 0 なら消える。
usage: python -X utf8 logic36_logic.py 置き方.pkl はじめの数,… コマの数"""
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


def simulate(D, start, F):
    N, L = D["N"], D["L"]; nm = list(L); ix = {n: i for i, n in enumerate(nm)}; lo, hi = -3 * N, N * F; alive = np.ones((len(nm), hi - lo), bool); S = np.arange(lo, hi); f0 = {"+": 1, "-": -1}
    for n in nm:                                                            # 型の輪は、前からずっと型を持っている（1 周目だけ直接入れる）
        if n[0] == "R" and n[1] != "'":
            alive[ix[n], :N] = np.isin((S[:N]) % N, (np.array(D["pat"][n[-1]][n[1:-1]]) + OPW) % N)
    alive[ix["U0"], (S >= 0) & (S < N)] = False                              # はじめの状態：0 番の命令、コマ 0
    E = []
    for a, ka, b, kb, m in D["kill"]:
        t = L[b][1] + GP * S + P * kb; E.append(np.c_[t, np.full(len(S), ix[a]), np.full(len(S), ix[b]), S, np.full(len(S), m)])
    tl = np.array([ix[f"T.{r}"] for r in D["regs"]])
    for i, r in enumerate(D["regs"]):
        E.append(np.c_[L[f"T.{r}"][1] + GP * S + P * 3, np.full(len(S), -1), np.full(len(S), i), S, np.zeros(len(S), int)])
    E = np.concatenate(E); E = E[np.argsort(E[:, 0], kind="stable")]; cnt = np.array(start, np.int64)
    # ±1 は、入り口の空きの枠がそろってから数を変える。入り口は上流で決まるので、1 コマずつ進めて調べる
    log, ops, p, hit = [], [], 0, np.zeros((len(tl), hi - lo), bool); pend = []

    def run(upto):
        nonlocal p
        q = int(np.searchsorted(E[:, 0], upto)); go(E[p:q, 1:], alive, lo, cnt, tl, hit); p = q
    for f in range(-2, F):
        for i, r in enumerate(D["regs"]):
            pend.append((L[f"T.{r}"][1] + GP * (N * f + OPW + CLEAR + 30), i, r, f))   # コマ f の ±1 が終わる時刻
    for r in D["regs"]:                                                     # この時刻には、入り口の列を消す衝突がコマ f の型の分まで済んでいる
        assert all(kb < 0 for a, ka, b, kb, m in D["kill"] if b[-len(r_ := f".{r}"):] == r_ and b[0] in "TAW")
    for t, i, r, f in sorted(pend):
        run(t); a, b = N * f - lo, N * (f + 1) - lo; gap = {n: tuple(np.flatnonzero(~alive[ix[f"{n}.{r}"], a:b]).tolist()) for n in INS}
        op = [o for o, pt in D["pat"].items() if all(gap[n] == tuple(x + OPW for x in pt[n]) for n in INS)] if any(gap.values()) else [""]
        if len(op) != 1:
            raise RuntimeError(f"コマ {f} カウンター {r}：型と違う空き {({n: g[:6] for n, g in gap.items()})}")
        if op[0]:
            ops.append((i, r, f))
            cnt[i] += f0[op[0]]
            if cnt[i] < 0:
                raise RuntimeError("数が負")
        st = [j for j in range(len(D["prog"])) if not alive[ix[f"U{j}"], a:b].any()]; part = [j for j in range(len(D["prog"])) if 0 < (~alive[ix[f"U{j}"], a:b]).sum() < N]
        log.append((f, r, op[0], cnt.tolist(), st, part))
    run(1 << 60)
    for i, r, f in ops:                                                     # ±1 をしているコマには、判定の宇宙船が 1 隻も来ない
        if hit[i, N * f - lo:N * (f + 1) - lo].any():
            raise RuntimeError(f"コマ {f}：±1 と 0 の判定が重なる")
    for i, r in enumerate(D["regs"]):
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


if __name__ == "__main__":
    D = pickle.load(open(sys.argv[1], "rb")); st = [int(x) for x in sys.argv[2].split(",")]; c, log = simulate(D, st, int(sys.argv[3]))
    for x in log:
        if x[2] or x[4] or x[5]:
            print("コマ", x[0], "カウンター", x[1], "操作", x[2] or "なし", "数", x[3], "状態", x[4], "途中の状態" if x[5] else "", x[5] or "")
    r = reference(D["prog"], st, 1000); print("回路の答え", c, "命令表の答え", r[0], "止まった" if r[2] == "H" else "", "一致" if c == r[0] else "★違う")
