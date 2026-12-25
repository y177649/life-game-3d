"""3,6/5：命令表どおりに命令を選ぶ回路を全部持つ機械（一般の配線プログラムの出力）の、全体の動画を作る（ffmpeg と Noto Sans CJK が要る）。
usage: python -X utf8 logic36_general_video.py 記録のフォルダ 出力.mp4 [並列の数] [静止画だけの時刻（秒）,…]
記録：logic36_general_record.py の出力（全部のセルを世代ごとに計算したもの）。
万能機械 U22 の場面は、セルの計算ではなく、論理の計算（logic36_logic.py の simulate。どの枠に宇宙船がいるか）から宇宙船の場所を求めて描く。画面にもそう書く。
色：役割ごと。明るい所 = はじめの静かな状態と、宇宙船の有無が変わっている所（＝信号が流れている所）"""
import glob
import json
import os
import subprocess
import sys
from multiprocessing import Pool

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter

import logic36_r110 as R
from logic36 import GP, P
from logic36_layout_proof import settle
from logic36_logic import CLEAR, OPW, phases, read_layout, simulate

W, H, FPS = 1920, 1080, 24; BG = np.array([13, 17, 27], np.float32); INK, SUB, DIM, GOLD = (240, 243, 250), (170, 180, 200), (96, 106, 130), (255, 208, 80); VW = 1330          # VW：左の、機械の絵の幅
ROLE = [("命令を選ぶ回路", (70, 150, 255)), ("0 かどうかの判定", (70, 215, 150)), ("±1 の手順を覚える輪", (190, 125, 255)), ("カウンターへ届ける列", (255, 150, 60)), ("信号を運ぶ中継", (120, 135, 165))]; RGB = np.array([c for _, c in ROLE], np.float32)
FACE = "/usr/share/fonts/opentype/noto/NotoSansCJK-%s.ttc"; NAME = "ABCDEFGH"


def font(s, w="Regular", C={}):
    if (s, w) not in C:
        C[s, w] = ImageFont.truetype(FACE % w, s, index=0)
    return C[s, w]


def text(d, x, y, s, size, c=INK, a="lm", w="Regular"):
    d.text((x, y), s, font=font(size, w), fill=tuple(int(v) for v in c), anchor=a)


def role(n):
    h = n.split(".")[0]
    if h[0] == "r" or h[0] == "g":
        return 4
    if h in ("T", "NT", "NQ") or h[0] in "VZ":
        return 1
    if h[0] in "RD" or h[:2] == "NC" or h[:3] == "NOP":
        return 2
    return 0 if h[0] in "US" else 3                                         # US：U・S・START。ほか：A・W・I・J・X・NSEL・K・L


class Machine:
    def __init__(self, path):
        self.D = D = settle(read_layout(path)); self.nm = nm = list(D["L"]); L = D["L"]; ev = {n: [] for n in nm}
        for a, ka, b, kb, m in D["kill"]:
            ev[a].append(ka); ev[b].append(kb)
        for n in nm:
            if not ev[n]:                                                   # カウンターの中の列（K・L）：衝突の表に出ない
                ev[n] = [-8, 8]
        self.d = np.array([L[n][0] for n in nm], float); self.t = np.array([L[n][1] for n in nm], float); self.q = np.array([L[n][2] for n in nm], float); self.ax = np.abs(self.d).argmax(1); self.s = self.d.sum(1); self.role = np.array([role(n) for n in nm])
        self.lo = np.array([min(ev[n]) for n in nm]) * 15. - 60; self.hi = np.array([max(ev[n]) for n in nm]) * 15. + 45; self.lo[nm.index("START")] = -10**9; self.FR = D["N"] * GP; self.T0 = int(min(L[c][1] + P * kb + GP * m for a, ka, c, kb, m in D["kill"] if a == "START")) - 800
        self.base = np.array([D["base"][r][0] for r in sorted(D["base"])], float); self.regs = sorted(D["regs"]); self.u0 = {j: min(ev[f"U{j}"]) * P + L[f"U{j}"][1] for j in range(len(D["prog"]))}
        k = np.array(nm) != "START"; w = np.linspace(0, 1, 60)[:, None]; e = (self.q[k] + self.d[k] * (self.lo[k][:, None] * (1 - w[..., None]) + self.hi[k][:, None] * w[..., None])).reshape(-1, 3); g = np.repeat(1., 60)[:, None] * (self.hi - self.lo)[k]; g = g.ravel(); o = [np.argsort(e[:, a]) for a in range(3)]; q = lambda u: np.array([e[o[a], a][np.searchsorted(np.cumsum(g[o[a]]), u * g.sum())] for a in range(3)]); self.c = (q(.02) + q(.98)) / 2      # 長さの重みをつけた 2〜98 % の範囲の真ん中
        x = np.linalg.norm(e - self.c, axis=1); o = np.argsort(x); self.r = x[o][np.searchsorted(np.cumsum(g[o]), .97 * g.sum())]
        V, C, I = [[], [], []], [], []                                      # 塊の横の位置 → 列
        for i in range(len(nm)):
            a = self.ax[i]; u, v = np.delete(self.q[i], a).astype(int); g = np.stack(np.meshgrid(np.arange(-1, 7), np.arange(-1, 7), indexing="ij"), -1).reshape(-1, 2) + [u, v]; V[a].append(np.c_[self.key(g), np.full(len(g), i)])
        self.look = []
        for a in range(3):
            x = np.concatenate(V[a]) if V[a] else np.zeros((1, 2), np.int64); self.look.append(x[np.argsort(x[:, 0], kind="stable")])

    key = staticmethod(lambda g: (g[:, 0].astype(np.int64) + 2**21) * 2**23 + g[:, 1].astype(np.int64) + 2**21)

    def path(self, only, step=60.):
        """列の通り道の点（宇宙船がいてもいなくても）"""
        i = np.flatnonzero(np.isin(self.role, only)); lo = np.maximum(self.lo[i], -2e6); n = np.maximum(2, ((self.hi[i] - lo) / step).astype(int)); c = np.repeat(np.arange(len(i)), n); w = lo[c] + (np.arange(len(c)) - np.repeat(np.cumsum(n) - n, n) + .5) * step; c = i[c]; return self.q[c] + self.d[c] * w[:, None], self.role[c]

    def column(self, p, out=0.):
        """塊ごとの列の番号（どの列でもなければ -1）と、列に沿った位置。out：列の終わりの先も、これだけ含める"""
        k = np.full(len(p), -1); w = np.zeros(len(p))
        for a in range(3):
            y = self.key(np.delete(p, a, 1)); t = self.look[a]
            for side in ("left", "right"):
                i = np.searchsorted(t[:, 0], y, side) - (side == "right"); i = np.clip(i, 0, len(t) - 1); c = t[i, 1]; z = (p[:, a] - self.q[c, a]) * self.s[c]; m = (t[i, 0] == y) & (k < 0) & (z > self.lo[c]) & (z < self.hi[c] + out); k[m] = c[m]; w[m] = z[m]
        return k, w

    def logic(self, n0, F):
        self.n0, self.F = n0, F; self.end, log = simulate(self.D, n0, F); self.state = []; self.ops = [(x[0], x[1], x[2], x[3]) for x in log if x[2]]
        c, j, f, want = dict(zip(self.regs, n0)), 0, 0, []                  # 命令表をじかに読む。+1 は同じコマ、-1 は次のコマに行われる。論理の計算の ±1 と、コマまで同じことを確かめる
        while j != "H" and f < F:
            v = self.D["prog"][j]; self.state.append((f, j)); r = v[1]
            if v[0] == "inc":
                want.append((f, r, "+")); c[r] += 1; j, f = v[2], f + 1
            elif c[r]:
                want.append((f + 1, r, "-")); c[r] -= 1; j, f = v[3], f + 2
            else:
                j, f = v[2], f + 1
        assert [x for x in want if x[0] < F] == [x[:3] for x in self.ops], (want, self.ops)

    def now(self, g):
        """いま動いている命令：U_j の空きが、列のはじめの衝突を通り始めた最後の j"""
        r = None
        for f, j in self.state:
            if self.u0[j] + f * self.FR - self.T0 <= g:
                r = j
        return r

    def fill(self, T, step):
        """論理の計算での、時刻 T の列の様子：列に沿って step マスごとの点の、(列, 位置, いる)"""
        ix, S, al = simulate(self.D, self.n0, self.F, T); N = self.D["N"]; PH = phases(self.D); K = len(PH); pos = np.full(N, np.searchsorted(PH, N // 2)); pos[:OPW] = np.searchsorted(PH, 1); pos[OPW:OPW + CLEAR] = np.searchsorted(PH, OPW + CLEAR); pos[PH] = np.arange(K); lo = np.maximum(self.lo, -2e6); n = np.maximum(2, ((self.hi - lo) / step).astype(int)); c = np.repeat(np.arange(len(n)), n); j = np.arange(len(c)) - np.repeat(np.cumsum(n) - n, n); w = lo[c] + (j + .5) * step
        s = np.round((T - self.t[c] - w / 15 * P) / GP).astype(np.int64); f, h = np.floor_divide(s, N), np.mod(s, N); i = f * K + pos[h] + 3 * K; row = np.array([ix[x] for x in self.nm])[c]; ok = (i >= 0) & (i < al.shape[1]); v = np.ones(len(c), bool); v[ok] = al[row[ok], i[ok]]; v[~ok & (row == ix["START"])] = False; return c, w, v


class View:
    def __init__(self, c, r, az, el=.42, zoom=1., mid=VW / 2):
        ca, sa, ce, se = np.cos(az), np.sin(az), np.cos(el), np.sin(el); self.right, self.up = np.array([-sa, ca, 0]), np.array([-se * ca, -se * sa, ce]); self.c, self.sc, self.mid = c, 500 / r * zoom, mid

    def __call__(self, p):
        p = np.asarray(p, float) - self.c; return np.stack([self.mid + p @ self.right * self.sc, 545 - p @ self.up * self.sc], -1)


def splat(xy, k, w):
    """役割ごとの色を足した絵と、量"""
    x, y = xy[:, 0], xy[:, 1]; m = (x > 1) & (x < W - 2) & (y > 1) & (y < H - 2); x, y, k, w = x[m], y[m], k[m], w[m]; i, j = np.floor(x).astype(int), np.floor(y).astype(int); fx, fy = x - i, y - j; b = np.zeros((5, H * W), np.float32)
    for dx, dy, f in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
        b += np.bincount(((j + dy) * W + i + dx) + k * (W * H), f * w, 5 * W * H).reshape(5, -1).astype(np.float32)
    return b.reshape(5, H, W)


def tint(b, gain, lift=0.):
    """量を明るさに直す。重なっても白くつぶれず、いちばん多い役割の色が残る"""
    n = b.sum(0); c = np.tensordot(b, RGB / 255 * (1 - lift) + lift, (0, 0)) / np.maximum(n, 1e-6)[..., None]; return c * (1 - np.exp(-gain * n))[..., None]


def paint(base, hot, view, only=None, step=36., path=None):
    """base：(点, 役割)、hot：信号の流れている所の (点, 役割)。only：この役割だけを目立たせる。step：点の間隔（マス）。path：目立たせる役割の、列の通り道の (点, 役割)"""
    p, k = base; w = np.full(len(p), step * view.sc); b = splat(view(p), k, w)      # 1 本の線の、1 画素あたりの量が 1 になる重み
    if only is not None:
        on = np.isin(np.arange(5), only); a = tint(b * ~on[:, None, None], .13 if step > 100 else .3); c = b * on[:, None, None]; c = tint(c, 2.5); a = np.maximum(a, np.maximum(c, gaussian_filter(c, (3, 3, 0)) * .9)); a = a if path is None else np.maximum(a, tint(splat(view(path[0]), path[1], np.full(len(path[0]), 60. * view.sc)), 2.))
    else:
        a = tint(b * np.array([1, 1, 1, 1, .7], np.float32)[:, None, None], 2.2 if hot is None else .36 if step > 100 else 1.)
    if hot is not None and len(hot[0]):
        q, k = hot; h = splat(view(q), k, np.full(len(q), (48. if step < 100 else step) * view.sc)); real = step < 100; e = tint(np.stack([gaussian_filter(x, .8) for x in h]) if real else h, 3. if real else 1.1, .3 if real else .12); g = tint(np.stack([gaussian_filter(x[::2, ::2], 3.) for x in h]), 3. if real else .35).repeat(2, 0).repeat(2, 1); a = a + e * 1.05 + g * (.55 if real else .35)
    y = np.arange(H); a *= np.clip(np.minimum((y - 90) / 90, (990 - y) / 70), .13, 1)[:, None, None]      # 上と下の文字の所は、線を暗くする
    return Image.fromarray(np.clip(BG + a * (255 - BG), 0, 255).astype(np.uint8))


def line(j, i, short=False):
    n = NAME[i[1]]; to = lambda x: "止まる" if x == "H" else f"{x} へ"
    return (f"{n} を ＋1", f"→ {to(i[2])}") if i[0] == "inc" else (f"{n} が 0 なら {to(i[2])}", f"ちがえば −1 → {to(i[3])}")


def panel(im, M, num, j, title, sub, gen, halt, note=None):
    d = ImageDraw.Draw(im); text(d, 56, 58, title, 40, w="Bold"); text(d, 56, 108, sub, 23, SUB); text(d, VW, 58, f"第 {gen:,} 世代", 26, SUB, "rm"); x0 = 1390; d.rectangle([x0 - 40, 0, W, H], fill=tuple(int(v) for v in BG)); d.rounded_rectangle([x0 - 24, 36, W - 36, H - 36], 18, fill=(20, 26, 40)); n = len(M.D["prog"]); s = min(58, 640 // n); f = min(22, int(s * .62)); text(d, x0, 70, "プログラム（命令表）", 25, w="Medium")
    for i, v in enumerate(M.D["prog"]):
        y = 118 + s * i + s // 2; on = i == j and not halt; a, b = line(i, v)
        if on:
            d.rounded_rectangle([x0 - 12, y - s // 2 + 2, W - 48, y + s // 2 - 2], 8, fill=(46, 84, 150))
        text(d, x0, y, str(i), f, GOLD if on else DIM, w="Bold"); text(d, x0 + 44, y, a, f, INK if on else SUB); text(d, x0 + 232, y, b, f, INK if on else SUB)
    m = len(num); y0 = 118 + s * n + 34; text(d, x0, y0, "いまの数", 25, w="Medium"); w = 470 / min(m, 4)
    for i, v in enumerate(num):
        x, y = x0 + w * (i % 4) + w / 2 - 6, y0 + 62 + (i // 4) * 96; text(d, x - 26, y, NAME[i], 26, SUB, "mm"); text(d, x + 14, y, str(v), 50, GOLD, "mm", "Bold")
    if halt:
        text(d, (x0 + W - 48) / 2, H - 78, "止まった", 34, (110, 230, 160), "mm", "Bold")
    x = 56
    for r, (s_, c) in enumerate(ROLE):
        d.ellipse([x, 1012, x + 16, 1028], fill=c); text(d, x + 24, 1020, s_, 20, SUB); x += 24 + font(20).getlength(s_) + 26
    if note:
        text(d, 56, 972, note, 23, GOLD)
    return d


def marks(d, M, view, num, alpha=1.):
    q = view(M.base); near = min(np.linalg.norm(q[i] - q[j]) for i in range(len(q)) for j in range(i)) < 34
    for i, (x, y) in enumerate(q):                                          # 重なるほど近い時は、丸だけにする
        z = 6 if near else 11; d.ellipse([x - z, y - z, x + z, y + z], outline=GOLD, width=2 if near else 3); near or text(d, x + 18, y - 2, NAME[i], 26, GOLD, w="Bold")


def card(title, lines, small=()):
    im = Image.fromarray(np.broadcast_to(BG, (H, W, 3)).astype(np.uint8)); d = ImageDraw.Draw(im); y = 400 - 28 * len(lines); text(d, W / 2, y, title, 64, a="mm", w="Bold"); y += 110
    for s in lines:
        text(d, W / 2, y, s, 34, SUB, "mm"); y += 62
    y += 20
    for s in small:
        text(d, W / 2, y, s, 28, (140, 152, 178), "mm"); y += 48
    return im


class Record:
    BIN = 288

    def __init__(self, path):
        self.p = path; self.m = m = json.load(open(path + "/meta.json")); self.M = Machine(m["layout"]); assert m["mismatches"] == 0 and self.M.T0 == m["T0"]; self.M.logic(m["start"], m["gens"] // m["FR"] + 3); self.G = sorted(int(os.path.basename(f)[2:-4]) for f in glob.glob(path + "/f_*.npy")); self.C = sorted(int(os.path.basename(f)[2:-4]) for f in glob.glob(path + "/c_*.npy")); self.ref = self.occ(self.load(self.G[0])[1:])
        self.stop = None

    def load(self, g):
        p = np.load(f"{self.p}/f_{g:09d}.npy"); k, w = self.M.column(p); m = k >= 0; self.rest = p[~m]; return p[m], k[m], w[m]

    def occ(self, kw):
        k, w = kw; b = np.floor(w / self.BIN).astype(np.int64); u, n = np.unique(k * 2**32 + b + 2**31, return_counts=True); return u, n

    def halted(self):
        """止まった合図：列 Z0 の、いちばん先の衝突の先を通る宇宙船が、はじめて見えた世代（記録のセルから）"""
        if self.stop is None:
            M = self.M; i = next(i for i, n in enumerate(M.nm) if n[0] == "Z" and any(v[0] == "dec" and v[2] == "H" and int(n[1:]) == j for j, v in enumerate(M.D["prog"]))); a = M.ax[i]; self.stop = 10**12
            for g in self.G[::4]:
                p = np.load(f"{self.p}/f_{g:09d}.npy"); u = np.delete(p - M.q[i], a, 1); w = (p[:, a] - M.q[i, a]) * M.s[i]
                if (((u >= -1) & (u < 7)).all(1) & (w > M.hi[i] - 25) & (w < M.hi[i] + 400)).any():
                    self.stop = g; break
        return self.stop

    def num(self, g):
        return [c for t, c in self.m["counts"] if t <= max(g, 400)][-1]

    def picture(self, g, view, only=None):
        p, k, w = self.load(g); M = self.M; u, n = self.occ((k, w)); U = np.union1d(u, self.ref[0]); a, b = np.zeros(len(U)), np.zeros(len(U)); a[np.searchsorted(U, u)] = n; b[np.searchsorted(U, self.ref[0])] = self.ref[1]; x = U[np.abs(a - b) >= 4]; c, z = x // 2**32, (x % 2**32) - 2**31
        z = (z[:, None] + (np.arange(6) + .5) / 6).ravel() * self.BIN; c = np.repeat(c, 6); q = M.q[c] + M.d[c] * z[:, None]; x = self.rest; j, _ = M.column(x, 10.**9)
        near = (np.abs(x[:, None] - M.base[None]).max(2) < 3000).any(1); o = np.where(j >= 0, M.role[j], np.where(near, 3, 4))                                  # 列の終わりの先へ抜けていく宇宙船は、その列の色。残りは銃とそのまわりで、カウンターの近くならカウンターへ届ける列、ほかは中継の色
        return paint((np.concatenate([p, x]), np.concatenate([M.role[k], o])), None if only is not None else (q, M.role[c]), view, only, path=None if only is None or not len(only) else M.path(only))


R_, U_ = None, None


def ui():
    """万能機械 U22（論理の計算）"""
    global U_
    if U_ is None:
        U_ = Machine("runs/logic_3-6-5_u22_layout.json.gz"); U_.logic([1, 2, 1, 0, 1, 0, 2, 1], 16); U_.rest = U_.fill(U_.T0, 700.)[2]
    return U_


def pull(z):
    """寄るほど、画面の中心をカウンターの集まりに近づける"""
    return 1 - 1 / z ** 1.5


def tz(i):
    """部品の紹介：全体から始めて、カウンターの集まりへ寄り、判定・輪のあとで少し引く"""
    e = lambda a, b: (lambda x: x * x * (3 - 2 * x))(min(1., max(0., (i - a) / (b - a)))); return 5. ** (e(70, 150) - .55 * e(220, 300) + .35 * e(330, 420) - .8 * e(690, 768))


def lens(i, n):
    """全体 → 中心へ寄る → 全体。1 で全体"""
    u = i / max(n - 1, 1); w = lambda a, b: min(1., max(0., (u - a) / (b - a))); e = lambda x: x * x * (3 - 2 * x); return 6. ** (e(w(.3, .45)) - e(w(.68, .83)))


def shot_u22(g, az, only=None, note=None, zoom=1.):
    M = ui(); c, w, v = M.fill(M.T0 + g, 700.); q = M.q[c] + M.d[c] * w[:, None]; h = v != M.rest; view = View(M.c * (1 - pull(zoom)) + M.base.mean(0) * pull(zoom), M.r, az, zoom=1.0 * zoom); im = paint((q[v], M.role[c][v]), (q[h], M.role[c][h]), view, only, 700.); num = list(M.n0)
    for f, r, op, cnt in M.ops:                                             # 静物が動き終わるのは、コマの始まりから 0.76 コマあとごろ。ここでは、部品の時刻から計算する
        if M.D["base"][r][1] + f * M.FR + 180 * GP - M.T0 <= g:
            num = cnt
    d = panel(im, M, num, M.now(g), "万能機械 U22", "どんな計算のプログラムも、数として読みこんで実行できる機械（設計：Korec 1996）", int(g), False, note); marks(d, M, view, num); return im


CUBE = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]]) - .5; BL = np.array([[0, 0, 1], [1, 0, 1], [0, 1, 0], [1, 1, 0]])


def around(g, r):
    """カウンター r の静物のまわりのセル（記録）"""
    c = np.load(f"{R_.p}/c_{g:09d}.npy").astype(int); c = c[c[:, 0] == r][:, 1:]; return c[(c[:, 2] > -44) & (np.abs(c[:, :2]) < 24).all(1)]


def event(v, r):
    """宇宙船が来てから、静物が動き終わるまでの前後だけを、コマごとの世代の一覧にする。返り値：(一覧, 動き終わった世代)"""
    n = [len(around(g, r)) for g in v]; a = [i for i in range(1, len(v)) if n[i] != 4 or n[i - 1] != 4]; i, j = max(0, a[0] - 10), min(len(v), a[-1] + 2); w = v[i:j]; k = 2 if len(w) < 130 else 1; w = [g for g in w[::max(1, len(w) // 260)] for _ in range(k)]; return w + [v[j - 1]] * 36, v[min(a[-1], len(v) - 1)]


def close(i, r, up, done):
    """静物のまわり（記録のセル）"""
    now = next(c for t, c in R_.m["counts"] if t >= done)[r]; now = now if i >= done else now - 1 if up else now + 1; c = around(i, r); still = np.zeros(len(c), bool); code = lambda x: x @ [1, 200, 40000]
    for v in range(4):
        m = np.isin(code(c), code(BL + [0, 0, 15 * v])); z = (np.abs(c[:, :2]) <= 4).all(1) & (np.abs(c[:, 2] - 15 * v) <= 4); still |= m if m.sum() == 4 == z.sum() else False
    im = Image.fromarray(np.broadcast_to(BG, (H, W, 3)).astype(np.uint8)); d = ImageDraw.Draw(im); az, el, sc = .5, .2, 13.5; ca, sa, ce, se = np.cos(az), np.sin(az), np.cos(el), np.sin(el); right, uu, to = np.array([-sa, ca, 0]), np.array([-se * ca, -se * sa, ce]), np.array([ce * ca, ce * sa, se]); mid = np.array([1, 1, 4.]); pr = lambda p: np.stack([700 + (p - mid) @ right * sc, 560 - (p - mid) @ uu * sc], -1)
    for v in range(3):
        x, y = pr(np.array([1, 1, 15. * v + .5])); on = v == now; d.line([x - 150, y, x + 150, y], fill=(52, 62, 88), width=2); text(d, x + 190, y, str(v), 40, GOLD if on else DIM, "mm", "Bold")
    F = [((4, 5, 6, 7), 1.), ((1, 2, 6, 5), .72), ((2, 3, 7, 6), .55)]      # 見える 3 面：上、+x、+y
    for n in np.argsort(c @ to):
        col = np.array(GOLD if still[n] else (110, 185, 255), float)
        for f, s in F:
            q = pr(CUBE[list(f)] + c[n]); d.polygon([tuple(v) for v in q], fill=tuple(int(v * s) for v in col), outline=tuple(int(v * s * .55) for v in col))
    text(d, 56, 58, f"カウンター {NAME[r]} を {'＋1' if up else '−1'} する所を、近くで見る", 40, w="Bold"); text(d, 56, 108, "黄色の 4 つのセルの高さが、数を表す。下から来る宇宙船（青）が" + ("何度も当たって、1 目盛り上げる" if up else "当たって、1 目盛り下げる"), 23, SUB); text(d, W - 56, 58, f"第 {i:,} 世代", 26, SUB, "rm"); text(d, 1330, 470, NAME[r], 110, SUB, "mm"); text(d, 1530, 460, str(now), 260, GOLD, "mm", "Bold"); text(d, W - 56, 1020, "全部のセルを計算した記録", 20, DIM, "rm"); return im


def still_machine(path, az):
    M = Machine(path); M.logic([1] * len(M.regs), 3); c, w, v = M.fill(M.T0, 36.); q = M.q[c] + M.d[c] * w[:, None]; view = View(M.c, M.r, az, zoom=.95); im = paint((q[v], M.role[c][v]), None, view); return im.crop((VW // 2 - 460, 85, VW // 2 + 460, 1005)), M


def gallery(az):
    im = Image.fromarray(np.broadcast_to(BG, (H, W, 3)).astype(np.uint8)); d = ImageDraw.Draw(im); text(d, W / 2, 70, "部品も配線のしかたも同じ。変えるのは、プログラム（命令表）だけ", 42, a="mm", w="Bold")
    for i, (f, n, s) in enumerate([("move", "足し算", "A を B に足す"), ("double", "2 倍", "A の 2 倍を B に入れる"), ("copy", "写す", "A を B と C に写す"), ("mul", "掛け算", "A × B を C に入れる")]):
        a, M = still_machine(f"runs/logic_3-6-5_{f}_layout.json.gz", az); a = a.resize((440, 440), Image.LANCZOS); x = 32 + 468 * i; im.paste(a, (x, 130)); x += 220; text(d, x, 610, n, 38, a="mm", w="Bold"); text(d, x, 656, s, 24, SUB, "mm")
        for j, v in enumerate(M.D["prog"]):
            t = "　".join(line(j, v)); text(d, x - 205, 720 + 42 * j, f"{j}　{t}", 20, SUB)
    text(d, W / 2, 1025, "4 つとも、同じ配線プログラムに命令表をわたして作った配置", 24, DIM, "mm"); return im


def plan(rec):
    """場面の一覧：(コマの数, 関数, 引数を作る関数)"""
    global R_
    R_ = R_ or Record(rec); M = R_.M; prog = "写す" if len(M.regs) == 3 else "掛け算"; n0 = R_.m["start"]; mul = len(M.regs) == 4; end = R_.m["counts"][-1][1]; out = []; add = lambda n, f, *a: out.append((n, f, a)); cells = "約 1,030 万" if mul else "約 750 万"
    ask = f"{n0[0]} × {n0[1]}" if mul else f"{n0[0]} を 2 か所に写す"; add(130, card, "3次元ライフゲームの中の計算機", ["規則 3,6/5 だけで動く、宇宙船でできた機械", "プログラムを入れかえれば、足し算も掛け算もできる"], ["専用の配線ではなく、命令を選ぶ回路を全部持つ機械です"])
    az = lambda t: .55 + .0011 * t; t = 0; T = [("tour", "機械の全体", "線は、どれも宇宙船が並んで飛んでいる行列。点 1 つが宇宙船 1 隻", None), ("tour", "カウンター（黄色い丸）", "数を覚える装置。中の 4 つのセルの高さが、数を表す", ()), ("tour", "命令を選ぶ回路", "いまプログラムの何番目にいるかを覚えて、次の命令へ進める", (0,)), ("tour", "0 かどうかの判定", "数が 0 かどうかで、次に進む命令を変える。くり返しや、止まることができるのは、この装置のおかげ", (1,)), ("tour", "±1 の手順を覚える輪", "数を 1 つ動かすのに要る、宇宙船の並べ方を、輪の中でずっと回している", (2,)), ("tour", "カウンターへ届ける列", "選ばれたカウンターだけに、±1 の宇宙船を届ける", (3,)), ("tour", "信号を運ぶ中継", "部品と部品をつなぐ配線。いちばん数が多い", (4,))]
    for x in T:
        n = 120 if x[3] is None else 108; add(n, "tour", x, t); t += n
    last = 0; G = [g for g in R_.G if g <= min(R_.halted() + 30 * R_.m["every"], R_.G[-1])]; ins = {}
    for i in range(1, len(R_.m["counts"])):                                # 細かい記録のある所だけ、近くで見る
        g, a = R_.m["counts"][i]; b = R_.m["counts"][i - 1][1]; r = next(r for r in range(len(a)) if a[r] != b[r]); v = [c for c in R_.C if g - 3900 <= c <= g + 200]
        if len(v) > 100:
            ins[g] = (r, a[r] > b[r], v)
    k = []
    for g in G:
        for x in [x for x in ins if last < x <= g]:
            k and add(len(k), "run", k, t, ask); t += len(k); k = []; r, up, v = ins[x]; v, e = event(v, r); add(len(v), "close", v, r, up, e)
        last = g; k.append(g)
    add(len(k), "run", k, t, ask); t += len(k); add(84, "run", [G[-1]] * 84, t, ask); ans = f"{n0[0]} × {n0[1]} = {end[2]}" if mul else f"A の {n0[0]} が、B と C に写って止まった"
    add(130, card, ans, ["ここまでは、" + cells + "個のセルから始めて、全部のセルを世代ごとに計算した記録", f"論理の予想と、のべ {R_.m['compared']:,} 隻を照合して、食いちがいは 0"]); add(170, "gallery", 0)
    add(150, card, "どんな計算でもできる「万能機械」", ["同じ部品で、プログラムを数として読みこむ機械 U22 も配線できる", "命令 22 個、カウンター 8 個、列 1,620 本"], ["約 5 億セルあり、全部のセルの計算はまだできていません", "次の映像は、論理の計算で求めた宇宙船の場所から描いたものです"])
    add(1080, "u22", 0); add(190, card, "チューリング完全", ["どんなカウンター機械も、この部品で組み立てられる", "それが、この規則でどんな計算もできることの理由です"], ["証明は計算機と AI で確かめたもので、人による確認はまだ受けていません"]); return out


def shot(q):
    rec, i = q; P_ = plan.C if hasattr(plan, "C") else None
    if P_ is None:
        P_ = plan.C = plan(rec)
    for n, f, a in P_:
        if i < n:
            break
        i -= n
    if f is card:
        im = card(*a); fade = min(1., i / 14, (n - 1 - i) / 14)
    elif f == "tour":
        (_, ti, su, only), t = a; z = tz(t + i); v = View(R_.M.c * (1 - pull(z)) + R_.M.base.mean(0) * pull(z), R_.M.r, .55 + .0011 * (t + i), zoom=z, mid=W / 2); im = R_.picture(R_.G[0], v, only); d = ImageDraw.Draw(im); text(d, 56, 66, ti, 48, w="Bold"); text(d, 56, 126, su, 27, SUB); only and text(d, 56, 1020, "色のついた線が、この部品の宇宙船の通り道", 22, DIM); marks(d, R_.M, v, None) if only is None or only == () else None; fade = 1.
    elif f == "run":
        k, t, ask = a; g = k[i]; z = lens(i, n) if n > 300 else 1.; v = View(R_.M.c * (1 - pull(z)) + R_.M.base.mean(0) * pull(z), R_.M.r, .55 + .0011 * (t + i), zoom=1.0 * z); im = R_.picture(g, v); halt = g >= R_.halted(); d = panel(im, R_.M, R_.num(g), R_.M.now(g), ("掛け算の機械：" if len(R_.M.regs) == 4 else "写す機械：") + ask, "明るい所が、いま信号の流れている所", g, halt, "全部のセルを計算した記録"); marks(d, R_.M, v, None); fade = min(1., (i + 1) / 8)
    elif f == "close":
        v, r, up, e = a; im = close(v[i], r, up, e); fade = 1.
    elif f == "gallery":
        im = gallery(.6 + .0015 * i); fade = min(1., i / 14, (n - 1 - i) / 14)
    else:
        g = 1000 + i / n * ui().FR * 13.5; im = shot_u22(g, .55 + .0011 * i, zoom=lens(i, n), note="論理の計算による表示（全部のセルの計算ではありません）。はじめの数は一例"); fade = min(1., (i + 1) / 14, (n - 1 - i) / 14)
    a = np.asarray(im, np.float32); return (BG + (a - BG) * max(0., fade)).astype(np.uint8).tobytes()


if __name__ == "__main__":
    rec, out, n = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 2; L = plan(rec); tot = sum(x[0] for x in L); s = 0
    for x in L:
        print(round(s / FPS, 1), "秒", x[1] if isinstance(x[1], str) else "card", x[0], str(x[2][0])[:40], flush=True); s += x[0]
    print("合計", round(tot / FPS, 1), "秒", tot, "コマ", "止まった合図", R_.halted(), flush=True)
    if len(sys.argv) > 4:
        for v in sys.argv[4].split(","):
            i = min(tot - 1, int(float(v) * FPS)); Image.frombytes("RGB", (W, H), shot((rec, i))).save(out.replace(".mp4", f"_{v}.png"))
        sys.exit()
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
    with Pool(n) as p:
        for i, b in enumerate(p.imap(shot, ((rec, i) for i in range(tot)), 4)):
            ff.stdin.write(b)
            if i % 240 == 0:
                print(i, "/", tot, flush=True)
    ff.stdin.close(); print("★ 書いた", out, ff.wait())
