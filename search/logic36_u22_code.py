"""3,6/5：万能機械 U22 の、プログラムの番号 x（= R1）の読み方。命令表（logic36_compile.py の U22）を 1 周ごとにまとめたもの。
U22 は、番号 m を進めながら、x を m で割った余りで命令を決める。ρ = (x mod m) + 1 とする。
  次の命令へ：m を 1 増やす。ρ = m（余りが m - 1）の所は空欄で、飛ばす。R4 > 0 なら、R4 を 1 減らして、もう 1 つ先の命令へ
  命令（R4 = 0 のとき）：ρ = 3k + c（c = 0, 1, 2）と書く。m を ρ だけ戻し、R4 を k にしてから、c で分かれる
    c = 2：R2 と R3 を 1 ずつ増やす → ☆
    c = 1：R3 > 0 なら R3 を 1 減らす → ☆。R3 = 0 なら R0 を 1 増やして、次の命令へ
    c = 0：R2 > 0 なら R2 を 1 減らす → ☆。R2 = 0 で R0 > 0 なら R0 を 1 減らして、次の命令へ。どちらも 0 なら → ☆
    ☆ R4 = 0 なら止まる。そうでなければ R4 を 1 減らして、次の命令へ
R2 は入力、R0 は答え。R1 は、1 周のあいだに R7 へ移して戻すので、変わらない。
usage: python -X utf8 logic36_u22_code.py check [秒]        命令表をそのまま実行した結果（8 個の数、命令の数）と比べる
       python -X utf8 logic36_u22_code.py show x            番号 x のプログラムの命令を書く
       python -X utf8 logic36_u22_code.py find 上限 周の上限   入力で答えが変わる番号を、命令の数の少ない順に書く"""
import sys
import time

import numba as nb
import numpy as np


@nb.njit(cache=True)
def table(T, s, lim):
    """命令表をそのまま実行する：(命令の数。止まらなければ -1, 終わりの数)"""
    c = s.copy(); i = n = 0; H = len(T)
    while i < H and n < lim:
        n += 1; k, r, a, b = T[i]
        if k == 0:
            c[r] += 1; i = a
        elif c[r] == 0:
            i = a
        else:
            c[r] -= 1; i = b
    return (n if i == H else -1), c


@nb.njit(cache=True)
def code(x, y, lim):
    """上の読み方で実行する。はじめは R1 = x、R2 = y、ほかは 0：(命令表での命令の数。lim 周で止まらなければ -1, 終わりの数, 周の数)"""
    r0, r2, r3, r4, m, u, v, n = 0, y, 0, 0, 0, 0, 0, 0                     # u = R5、v = R6
    for w in range(lim):
        n += 2 * x + 1 + 1 + 2 * u + 1; m += 1; rho = x % m + 1; n += 4 * x + 3; q = x // m       # q1・q3 で x を移す。q6。q4・q6 で R5 を R6 へ。q7・q9・q10・q12 を x 回と、q7・q9・q10
        n += q * (1 + 2 * m + 1)                                            # 1 まわりするたびに、q7（0）、q4・q6 を m 回、q4（0）
        n += 1; u, v = rho, m - rho                                         # q13
        if v == 0:
            continue
        n += 2                                                              # q14、q16
        if r4 > 0:
            r4 -= 1; continue
        k, c = rho // 3, rho % 3; r4 = k; m -= rho; u = 0; n += 4 * k + c + 1; star = True         # q18・q20・q22・q23
        if c == 2:
            r2 += 1; r3 += 1; n += 2
        elif c == 1:
            n += 1
            if r3:
                r3 -= 1
            else:
                r0 += 1; n += 1; star = False
        else:
            n += 1
            if r2:
                r2 -= 1
            else:
                n += 1
                if r0:
                    r0 -= 1; star = False
        if star:
            n += 1
            if r4 == 0:
                return n, np.array([r0, x, r2, r3, 0, 0, v, 0]), w + 1
            r4 -= 1
    return -1, np.array([r0, x, r2, r3, r4, u, v, 0]), lim


def prog():
    from logic36_compile import MACHINES
    P = MACHINES["u22"]; H = len(P); f = lambda a: H if a == "H" else a; return np.array([[q[0] == "dec", q[1], f(q[2]), f(q[3]) if len(q) > 3 else 0] for q in P], np.int64)


def show(x, most=60):
    out = []
    for m in range(1, most):
        r = x % m + 1
        if r < m:
            out.append((m, r // 3, ("R2 -1（0 なら R0 -1）", "R3 -1（0 なら R0 +1）", "R2 +1, R3 +1")[r % 3], f"m を {m - r} に戻す"))
    return out


@nb.njit(cache=True)
def find(a, top, lim):
    """入力 0〜3 の全部で止まり、答えが入力で変わる番号：(入力 1 での命令の数, 番号, 答え 4 つ)"""
    out = [(np.int64(0), 0, 0, 0, 0, 0)][:0]
    for x in range(a, top, 2):
        A = [0, 0, 0, 0]; big = 0; ok = True
        for y in (1, 2, 0, 3):
            n, c, w = code(x, y, lim)
            if n < 0:
                ok = False; break
            A[y] = c[0]
            if y == 1:
                big = n
        if ok and not A[0] == A[1] == A[2] == A[3]:
            out.append((big, x, A[0], A[1], A[2], A[3]))
    return out


if __name__ == "__main__":
    if sys.argv[1] == "check":
        T = prog(); t = time.time(); sec = float(sys.argv[2]) if len(sys.argv) > 2 else 30; k = h = 0; x = 0
        while time.time() - t < sec:
            for y in (0, 1, 2, 5):
                n, c, w = code(x, y, 300); a, b = table(T, np.array([0, x, y, 0, 0, 0, 0, 0]), n if n > 0 else 20000); k += 1; assert (a == n and (b == c).all()) if n > 0 else a < 0, (x, y, n, a, b, c); h += n > 0
            x += 1
        print("★ 命令表と同じ", "番号 0〜", x - 1, "入力 0・1・2・5", k, "通り、止まったもの", h)
    elif sys.argv[1] == "show":
        for v in show(int(sys.argv[2])):
            print("m = %d：k = %d、%s、%s" % v)
        print([(y, *code(int(sys.argv[2]), y, 10**5)) for y in range(4)])
    else:
        t = time.time(); r = sorted(find(1, int(sys.argv[2]), int(sys.argv[3]))); print(len(r), "個", round(time.time() - t), "秒"); [print(v) for v in r[:12]]
