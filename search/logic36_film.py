"""3,6/5 の 1+1 の記録を、学術風の動画にする：語り（字幕つき）と図と曲。声は logic36_film_voice.py、曲は logic36_film_music.py（ffmpeg が要る）。
usage: python -X utf8 logic36_film.py 配置 記録.npz 音.wav 出力.mp4 [見本の時刻（秒）,…]"""
import os
import subprocess
import sys
from multiprocessing import Pool

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

import logic36_film_voice as VO
import logic36_r110 as R
from logic36_independent import read, run
from logic36_layout_proof import check
from logic36_logic import read_layout
from logic36_video import CORN, FACE
from logic36_whole import cull_table
from logic36_whole_video import BLOCK, Scene

W, H, FPS = 1920, 1080, 24; INK, SUB, GOLD, RULE, DIM = (238, 233, 220), (158, 158, 160), (214, 182, 116), (120, 116, 104), (124, 132, 150)
COL = np.array([(104, 160, 214), (92, 100, 120), (226, 142, 84), (206, 92, 122), (120, 124, 134)], float)      # 論理、中継、カウンターへ、始まり、そのほか
SHOT = [("title", 0, 8), ("rule", 8, 28), ("gun", 28, 44), ("all", 44, 60), ("run1", 60, 76), ("minus", 76, 88), ("run2", 88, 96), ("plus", 96, 120), ("run3", 120, 132), ("halt", 132, 144), ("result", 144, 160), ("notes", 160, 176)]
VOICE = "results/film2"                                                      # 語りの声（logic36_film_voice.py が作る）


def font(s, w=400, it=False, C={}):
    if (s, w, it) not in C:
        f = ImageFont.truetype("C:/Windows/Fonts/" + ("cambriai.ttf" if it else "NotoSerifJP-VF.ttf"), s); it or f.set_variation_by_axes([w]); C[s, w, it] = f
    return C[s, w, it]


def text(d, x, y, s, size, c=INK, a="lm", w=400, sp=0, it=False):
    if tuple(c) == BG:                                                      # まだ出ていない文字は描かない
        return
    f = font(size, w, it)
    if sp:                                                                  # 字間をあける
        ws = [f.getlength(ch) + sp for ch in s]; x -= {"l": 0, "m": (sum(ws) - sp) / 2, "r": sum(ws) - sp}[a[0]]
        for ch, v in zip(s, ws):
            d.text((x, y), ch, font=f, fill=c, anchor="l" + a[1]); x += v
    else:
        d.text((x, y), s, font=f, fill=c, anchor=a)


def ease(u):
    u = min(1., max(0., u)); return u * u * (3 - 2 * u)


BG = (24, 39, 69)                                                            # 背景のおおよその色


def mix(c, k, bg=BG):
    return tuple(int(b + (a - b) * k) for a, b in zip(c, bg))


yy, xx = np.mgrid[:H, :W]; VIG = np.exp(-(((xx - W / 2) / (W * .62)) ** 2 + ((yy - H * .46) / (H * .7)) ** 2))[..., None]; PAPER = (np.array([15, 24, 44]) + VIG * np.array([13, 22, 36])).astype(np.float32)
base_im = lambda: Image.fromarray(PAPER.astype(np.uint8))


class Film:
    def __init__(self, path, rec, gun):
        D = read_layout(path); z = np.load(rec); self.F, self.C, self.N, base = z["frames"], z["close"], z["counts"], z["base"]; self.S = S = Scene(D, base); R.init("runs/logic36_parts"); g_ = check("runs/logic36_parts", D)[2]; ev = {n: [] for n in D["L"]}
        for a, ka, c, kb, m in D["kill"]:
            ev[a].append(ka); ev[c].append(kb)
        S.cut = cull_table("runs/logic36_parts", D, g_, ev)[0]; self.G, i = np.unique(self.F[:, 0], return_index=True); self.at = np.append(i, len(self.F)); self.base = np.asarray(base, float); p = self.F[:self.at[1], 1:]; p = p[S.cls(p) != 3]; self.c = (p.max(0) + p.min(0)) / 2.; self.R = np.linalg.norm(p - self.c, axis=1).max()
        n, l = next((n, l) for n, l in D["L"].items() if n[0] == "Z"); a = R.ax(l[0]); s = l[0][a]; end = 15 * max([kb for _, _, b, kb, _ in D["kill"] if b == n]); u = self.F[:, 1:] - np.asarray(l[2]); v = np.delete(u, a, 1); m = ((v >= -3) & (v <= 9)).all(1) & (u[:, a] * s > end + 20); self.stop = int(self.F[m][:, 0].min())
        z = np.load(gun); self.gc, self.gi, self.gm = z["c"], z["i"], z["m"]; self.cap = [(a - .3, b + .7, c) for a, b, c in VO.times(VOICE, SHOT) if c]

    num = lambda self, g: self.N[self.N[:, 0] <= g][-1][1:].tolist()

    # ---- 部品の図
    def head(self, d, no, ti, en, g=None):
        text(d, 96, 78, no, 30, GOLD, w=500); x = 96 + font(30, 500).getlength(no) + 28; text(d, x, 78, ti, 30, INK, w=500); text(d, 96, 120, en, 24, SUB, it=True); d.line([96, 146, W - 96, 146], fill=RULE, width=1)
        if g is not None:
            text(d, W - 96, 78, f"第 {g:,} 世代", 28, INK, "rm")

    def algo(self, d, on, num, k=1.):
        x, y = 1430, 230; text(d, x, y, "手順", 25, GOLD, w=500); text(d, x + 70, y, "A に B を足す", 25, INK); d.line([x, y + 26, W - 96, y + 26], fill=RULE)
        for i, s in enumerate(("A = 0 なら 停止", "A ← A − 1", "B ← B + 1", "1 へ戻る")):
            yy = y + 66 + 48 * i; c = INK if i == on else DIM
            if i == on:
                d.rectangle([x - 18, yy - 19, x - 14, yy + 19], fill=GOLD)
            text(d, x, yy, f"{i + 1}", 25, GOLD if i == on else DIM); text(d, x + 42, yy, s, 27, c, w=500 if i == on else 400)
        d.line([x, y + 246, W - 96, y + 246], fill=RULE)
        for j, n in enumerate(num):
            X = x + 95 + 205 * j; text(d, X, y + 310, "AB"[j], 34, SUB, "mm", it=True); text(d, X, y + 405, str(n), 112, GOLD, "mm", w=300)

    def machine(self, g, az, el, zoom=1., show=(1, 1, 1, 1, 1), cx=700, glow=1., ring=1.):
        i = int(np.abs(self.G - g).argmin()); p = self.S.tidy(self.F[self.at[i]:self.at[i + 1], 1:]); k = self.S.cls(p); ca, sa, ce, se = np.cos(az), np.sin(az), np.cos(el), np.sin(el); r, u, to = np.array([-sa, ca, 0]), np.array([-se * ca, -se * sa, ce]), np.array([ce * ca, ce * sa, se]); sc = 780 / self.R * zoom

        def pr(q):
            q = np.asarray(q, float) - self.c; z = q @ to / self.R; f = 3.2 / (3.2 - z); return cx + q @ r * sc * f, 560 - q @ u * sc * f, z
        x, y, z = pr(p); w = np.asarray(show, float)[k] * np.clip(.62 + .38 * z, .3, 1.1) * np.clip((y - 152) / 70, 0, 1) * np.clip((902 - y) / 70, 0, 1) * (np.clip((1400 - x) / 90, 0, 1) if cx < 900 else 1); m = (x > 1) & (x < W - 3) & (y > 150) & (y < 905) & (w > 0); a = np.zeros((H, W, 3), np.float32); xi, yi = x[m].astype(int), y[m].astype(int); c = (COL[k[m]] * w[m][:, None]).astype(np.float32)
        for dx, dy, v in ((0, 0, 1.), (1, 0, .75), (0, 1, .75), (1, 1, .55)):
            np.maximum.at(a, (yi + dy, xi + dx), c * v)
        b = np.asarray(Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(7)), np.float32); im = Image.fromarray(np.clip(PAPER + a + b * 1.5 * glow, 0, 255).astype(np.uint8)); d = ImageDraw.Draw(im)
        if ring > 0:
            for j, q in enumerate(self.base):
                X, Y, _ = pr(q); d.ellipse([X - 15, Y - 15, X + 15, Y + 15], outline=mix(GOLD, ring), width=2); text(d, X + 24, Y, "AB"[j], 28, mix(GOLD, ring), it=True)
        return im, d

    def vox(self, cells, cols, c0, az, el, sc, cx, cy, guides=()):
        ca, sa, ce, se = np.cos(az), np.sin(az), np.cos(el), np.sin(el); r, u, to = np.array([-sa, ca, 0]), np.array([-se * ca, -se * sa, ce]), np.array([ce * ca, ce * sa, se]); im = Image.new("RGB", (2 * W, 2 * H)); d = ImageDraw.Draw(im); pr = lambda q: np.stack([(np.asarray(q, float) - c0) @ r * sc * 2 + 2 * cx, 2 * cy - (np.asarray(q, float) - c0) @ u * sc * 2], -1)
        if len(cells):
            o = np.argsort(cells @ to); s = set(map(tuple, cells.tolist())); vis = [f for f in FACE if np.dot(f[0], to) > 0]; pts = pr(cells[:, None] + CORN[None])
            for i in o:
                x, y, z = cells[i].tolist(); q = pts[i]
                if not (-60 < q[0][0] < 2 * W + 60 and 2 * 160 < q[0][1] < 2 * 900):
                    continue
                for n, ix, sh in vis:
                    if (x + n[0], y + n[1], z + n[2]) not in s:
                        d.polygon([tuple(q[k]) for k in ix], fill=tuple(int(v * sh) for v in cols[i]), outline=tuple(int(v * sh * .5) for v in cols[i]))
        a = np.asarray(im.resize((W, H), Image.LANCZOS), np.float32); b = np.asarray(Image.fromarray(a.astype(np.uint8)).filter(ImageFilter.GaussianBlur(14)), np.float32); m = (a.max(2, keepdims=True) > 24) * np.clip(a.max(2, keepdims=True) / 60, 0, 1); return Image.fromarray(np.clip((PAPER + b * .55) * (1 - m) + a, 0, 255).astype(np.uint8)), lambda q: pr(q) / 2

    def close(self, r, g, no, ti, en, tot, on, u):
        C = self.C; q = C[(C[:, 1] == r)]; gs = np.unique(q[:, 0]); g = int(gs[np.abs(gs - g).argmin()]); lo = self.win[0]; m = q[(q[:, 0] >= lo) & (q[:, 0] <= g)]; sel = m[(m[:, 4] < -25) & (np.abs(m[:, 2:4] - 1) < 14).all(1)]; t = np.unique(sel[:, 0]); k = int(len(t) > 0) + int((np.diff(t) > 4).sum()); c = q[q[:, 0] == g][:, 2:]; c = c[(c[:, 2] > -34) & (c[:, 2] < 52)]
        still = np.zeros(len(c), bool)
        for v in range(4):
            s = np.isin(c @ [1, 100, 10000], (BLOCK + [0, 0, 15 * v]) @ [1, 100, 10000]) & (np.abs(c[:, :2]) < 2).all(1); w = (np.abs(c[:, :2]) <= 4).all(1) & (np.abs(c[:, 2] - 15 * v) <= 4); still |= s if s.sum() == 4 and w.sum() == 4 else False
        az = .4 + .35 * u; im, pr = self.vox(c, [GOLD if s else COL[2] for s in still], np.array([1., 1., 14.]), az, .16, 14.5, 700, 520); d = ImageDraw.Draw(im); rt = np.array([-np.sin(az), np.cos(az), 0])
        for v in range(4):                                                  # 目盛り
            if v == 3:
                break
            p = np.array([1, 1, 15 * v + .5]); (a, b), (e, f) = pr([p - rt * 18, p - rt * 9]); d.line([a, b, e, f], fill=SUB, width=2); (a, b), (e, f) = pr([p + rt * 9, p + rt * 18]); d.line([a, b, e, f], fill=SUB, width=2); text(d, e + 22, f, str(v), 30, INK)
        self.head(d, no, ti, en, g); n = self.num(g) if not still.any() else [*self.num(g)]; n[r] = round(float(c[still][:, 2].mean() - .5) / 15) if still.any() else n[r]; self.algo(d, on, n); text(d, 1430, 745, f"下から来た宇宙船　{min(k, tot)} / {tot} 隻", 27, INK); return im

    # ---- 場面
    def shot(self, name, u, s):
        """u：場面の中の進み（0〜1）、s：場面の中の秒"""
        f = lambda a, b=1.2: ease((s - a) / b)
        if name == "title":
            im, d = self.machine(0, .62 + .1 * u, .5, 1.25, (.30,) * 5, 960, .8, 0); k = f(.4, 1.2); text(d, W / 2, 380, "三次元ライフゲームにおける", 46, mix(INK, k), "mm", 400, 8); text(d, W / 2, 482, "1 + 1 の計算", 96, mix(INK, k), "mm", 500, 10); k = f(1.4, 1.2); d.line([W / 2 - 260 * k, 575, W / 2 + 260 * k, 575], fill=mix(GOLD, k), width=2)
            text(d, W / 2, 630, "Computing 1 + 1 in a Three-Dimensional Game of Life", 36, mix(GOLD, k), "mm", it=True); text(d, W / 2, 700, "規則 3,6/5（B5/S36）", 30, mix(SUB, f(2)), "mm"); return im
        if name == "rule":
            im = base_im(); q = np.array([(x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1)]) * 2; im, _ = self.vox(q, [GOLD if not v.any() else COL[0] * .8 for v in q], np.array([.5, .5, .5]), .55 + .5 * u, .42, 52, 480, 500); d = ImageDraw.Draw(im); self.head(d, "定義", "規則 3,6/5", "The rule: a cell looks only at its 26 neighbours"); text(d, 480, 800, "1 つのセル（金）と、まわりの 26 セル（青）", 27, mix(SUB, f(.8)), "mm"); X = 930
            for i, (a, b) in enumerate((("空間", "三次元の格子。各セルの値は、1 か 0。"), ("n", "まわりの 26 セルのうち、値が 1 のセルの数。"))):
                k = f(1 + i * 4.2); text(d, X, 290 + 66 * i, a, 30, mix(GOLD, k), w=500, it=a == "n"); text(d, X + 100, 290 + 66 * i, b, 30, mix(INK, k))
            k = f(6.6); d.line([X, 415, W - 96, 415], fill=mix(RULE, k)); text(d, X, 470, "値が 1 のセルは、n = 3 か 6 なら 1 のまま。", 32, mix(INK, k)); k = f(13.4); text(d, X, 535, "値が 0 のセルは、n = 5 なら 1 になる。", 32, mix(INK, k)); k = f(15.8); text(d, X, 600, "そのほかの場合、次の値は 0。", 32, mix(INK, k)); d.line([X, 655, W - 96, 655], fill=mix(RULE, k)); k = f(17); text(d, X, 715, "すべてのセルを、同時に更新する。", 32, mix(GOLD, k), w=500); return im
        if name == "gun":
            i = min(int(s * FPS), len(self.gi) - 2); c = self.gc[self.gi[i]:self.gi[i + 1]]; o = c - self.gm; w = (np.abs(o[:, 1]) < 200) & (o[:, 1] > -9); c, o = c[w], o[w]; im, _ = self.vox(c, [COL[0] if q > 14 else (150, 150, 152) for q in o[:, 1]], self.gm + np.array([0, 78 - 5 * u, 0]), .26 + .14 * u, .30, 10.6, 960, 520); d = ImageDraw.Draw(im); self.head(d, "図 1", "宇宙船の銃", "A gun of period 48 and its stream of spaceships"); text(d, 96, 850, "■ 銃", 25, (150, 150, 152)); text(d, 190, 850, "■ 宇宙船", 25, tuple(COL[0].astype(int))); return im
        az = lambda t: .62 + .0062 * (t - 52)                               # 全体の場面は、ゆっくり回し続ける
        if name == "all":
            im, d = self.machine(384 * int(s * 2), az(44 + s), .5, 1.05 + .06 * u, (f(.3, 2), f(2, 2), f(4, 2), f(6, 2), f(2, 2)), ring=f(8)); self.head(d, "図 2", "加算機の全体", "The whole machine: about 1.79 million cells at the start"); x, y = 1430, 230; text(d, x, y, "凡例", 25, GOLD, w=500); d.line([x, y + 26, W - 96, y + 26], fill=RULE)
            for i, (n, e) in enumerate((("論理の列", "次に何をするかを決める"), ("中継の列", "信号を運ぶ"), ("カウンターへの列", "数を増減し、0 を調べる"), ("始まりの合図", "はじめに 1 度だけ働く"))):
                k = f(.3 + 2 * i, 1.4); Y = y + 74 + 92 * i; d.rectangle([x, Y - 11, x + 22, Y + 11], fill=mix(COL[i], k)); text(d, x + 42, Y, n, 28, mix(INK, k), w=500); text(d, x + 42, Y + 38, e, 24, mix(SUB, k))
            k = f(8); text(d, x, y + 74 + 92 * 4, "◯ A, B", 28, mix(GOLD, k), w=500); text(d, x + 130, y + 74 + 92 * 4, "数を表すブロック", 25, mix(INK, k)); return im
        if name in ("run1", "run2", "run3", "halt"):
            a, b = {"run1": (6000, 96100), "run2": (97400, 156700), "run3": (161000, self.stop - 400), "halt": (self.stop, self.G[-1])}[name]; g = int(a + (b - a) * u); t = next(x[1] for x in SHOT if x[0] == name) + s; im, d = self.machine(g, az(t), .5, 1.11, glow=1 + (.9 * np.exp(-s) if name == "halt" else 0)); n = self.num(g); on = {"run1": 0 if s < 11 else 1, "run2": 2, "run3": 0 if s > 1.5 else 3, "halt": 0}[name]; self.head(d, "図 2", "加算機の全体", "The whole machine", int(self.G[np.abs(self.G - g).argmin()])); self.algo(d, on, n)
            if name == "halt":
                k = f(.2, 1); d.rectangle([1430, 712, W - 96, 782], outline=mix(GOLD, k), width=2); text(d, (1430 + W - 96) / 2, 746, "停止　HALT", 34, mix(GOLD, k), "mm", 500, 4)
            return im
        if name in ("minus", "plus"):
            x = int(self.N[1 if name == "minus" else 2][0]); fr = int(s * FPS)
            if name == "minus":
                self.win = (x - 720, x - 100); return self.close(0, x - 720 + 620 * min(1, fr / 264), "図 3", "減算：A ← A − 1", "Two spaceships lower the block by one unit", 2, 1, u)
            self.win = (x - 3680, x); return self.close(1, x - 3680 + (4 * fr if fr < 196 else 784 + 8 * (fr - 196)), "図 4", "加算：B ← B + 1", "Twenty-two spaceships raise the block by one unit", 22, 2, u)
        im = base_im(); d = ImageDraw.Draw(im)
        if name == "result":
            self.head(d, "結果", "1 + 1 = 2", "Result"); k = f(.6, 1.6); text(d, W / 2, 300, "1 + 1 = 2", 130, mix(GOLD, k), "mm", 300, 12)
            for i, (a, b) in enumerate((("はじめのセルの数", "1,792,009"), ("A の数の変化", "1 → 0"), ("B の数の変化", "1 → 2"), ("停止の合図が記録に現れた世代", f"{self.stop:,}"), ("論理の予想との食いちがい", "0"))):
                k = f(2 + i * .8); Y = 470 + 74 * i; d.line([430, Y - 37, 1490, Y - 37], fill=mix(RULE, k)); text(d, 450, Y, a, 31, mix(INK, k)); text(d, 1470, Y, b, 33, mix(GOLD, k), "rm", 500)
            k = f(6.4); d.line([430, 803, 1490, 803], fill=mix(RULE, k)); text(d, W / 2, 860, "9,600 世代ごとに、宇宙船のあるなしを、論理の予想と 1 隻ずつ照合した。", 27, mix(SUB, k), "mm"); return im
        self.head(d, "注記", "この計算について", "Remarks"); L = (("一", "この機械は、1 + 1 を短い時間で計算するために作った、専用の配線である。"), ("二", "同じ部品で、どんなカウンター機械も組めること（チューリング完全性）の証明は、"), ("", "人による確認をまだ受けていない。"), ("三", "三次元の場面は、すべて計算の記録から描いた。見やすいように、セルの一部を省いた。"))
        for i, (a, b) in enumerate(L):
            k = f(.8 + .9 * i); Y = 250 + 62 * i; text(d, 200, Y, a, 32, mix(GOLD, k), w=500); text(d, 270, Y, b, 32, mix(INK, k))
        k = f(5.5); d.line([200, 530, W - 200, 530], fill=mix(RULE, k)); text(d, 200, 580, "参考文献", 28, mix(GOLD, k), w=500); text(d, 200, 634, "C. Bays, “Candidates for the Game of Life in Three Dimensions”, Complex Systems 1 (1987) 373–400.", 29, mix(INK, k), it=True); k = f(7); text(d, 200, 730, "プログラムと記録", 28, mix(GOLD, k), w=500); text(d, 480, 730, "github.com/y177649/life-game-3d", 29, mix(INK, k), it=True)
        text(d, 200, 854, "声", 28, mix(GOLD, k), w=500); text(d, 480, 854, "VOICEVOX:青山龍星", 28, mix(INK, k)); text(d, 200, 792, "曲", 28, mix(GOLD, k), w=500); text(d, 480, 792, "この動画のために、プログラムで作曲・合成したもの", 28, mix(INK, k)); text(d, 200, 916, "制作", 28, mix(GOLD, k), w=500); text(d, 480, 916, "プログラム、字幕、曲の作成に AI（Claude）を使った", 28, mix(INK, k)); return im

    def frame(self, t):
        name, a, b = next(x for x in SHOT if t < x[2]); im = self.shot(name, (t - a) / (b - a), t - a); d = ImageDraw.Draw(im)
        for p, q, s in self.cap:
            if p <= t < q:
                k = ease((t - p) / .5) * ease((q - t) / .4); d.line([W / 2 - 34, 928, W / 2 + 34, 928], fill=mix(GOLD, k, (17, 27, 49)), width=2); text(d, W / 2, 984, s, 38, mix(INK, k, (17, 27, 49)), "mm", 500, 1)
        same = {("all", "run1"), ("run3", "halt")}; i = [x[0] for x in SHOT].index(name); k = 1.                # 場面の間は、黒を通してつなぐ
        k = min(k, 1 if i and (SHOT[i - 1][0], name) in same else ease((t - a) / (.6 if i else 2.))); k = min(k, 1 if i + 1 < len(SHOT) and (name, SHOT[i + 1][0]) in same else ease((b - t) / (.45 if i + 1 < len(SHOT) else 3.)))
        return im if k >= 1 else Image.eval(im, lambda v: int(v * k))


def make_gun(p, n):
    c = read("runs/gun_3-6-5_p48_min58.rle3"); a = int(np.argmax(np.ptp(run(c, 480), axis=0))); c = np.roll(c, 1 - a, axis=1); m = c.mean(0); c = run(c, 480); L, i = [], [0]
    for _ in range(n):
        L.append(c[np.abs(c - m)[:, 1] < 215]); i.append(i[-1] + len(L[-1])); c = run(c, 1); c = c[np.abs(c - m)[:, 1] < 260]
    np.savez_compressed(p, c=np.concatenate(L), i=i, m=m)


def part(a):
    args, i0, i1, out = a; F = Film(*args); ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p", out], stdin=subprocess.PIPE)
    for i in range(i0, i1):
        ff.stdin.write(F.frame(i / FPS).tobytes())
    ff.stdin.close(); return ff.wait()


def main(path, rec, music, out, only=None):
    gun = out.replace(".mp4", "_gun.npz"); os.path.exists(gun) or make_gun(gun, 16 * FPS + 2); args = (path, rec, gun)
    if only:
        F = Film(*args); print("止まった合図", F.stop, "数", F.N.tolist()); ims = [F.frame(float(t)).resize((W // 2, H // 2), Image.LANCZOS) for t in only.split(",")]; s = Image.new("RGB", (W, H // 2 * -(-len(ims) // 2)))
        for i, im in enumerate(ims):
            s.paste(im, (i % 2 * (W // 2), i // 2 * (H // 2)))
        return s.save(out.replace(".mp4", ".png"))
    N = SHOT[-1][2] * FPS; K = 24; cut = [N * i // K for i in range(K + 1)]; ps = [out.replace(".mp4", f"_p{i:02d}.mp4") for i in range(K)]
    with Pool(int(os.environ.get("NP", 6)), maxtasksperchild=4) as P:
        assert not any(P.map(part, [(args, cut[i], cut[i + 1], ps[i]) for i in range(K)], chunksize=1))
    open(out + ".txt", "w").write("".join(f"file '{os.path.basename(p)}'\n" for p in ps)); subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", out + ".txt", "-i", music, "-c:v", "copy", "-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "256k", "-movflags", "+faststart", "-shortest", out], check=True)
    [os.remove(p) for p in ps + [out + ".txt"]]


if __name__ == "__main__":
    main(*sys.argv[1:])
