"""はじめての人向けの解説動画を作る（ffmpeg が要る）。台本は explain_script.py、音は explain_sound.py、計算の記録は explain_data.py。
usage: python -X utf8 explain_video.py DIR 出力.mp4            DIR に data.pkl、v000.wav…、sound.wav を置く
       python -X utf8 explain_video.py DIR 出力.png 行[@進み具合],…   静止画の一覧だけ"""
import math
import os
import pickle
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from explain_script import SCRIPT
from explain_sound import BEAT, timeline

W, H, SH, SS, FPS = 1280, 720, 586, 2, 12                                    # SH：絵の部分の高さ（下は字幕）
PAPER, DARK, INK, GRAY, LINE = (255, 249, 233), (18, 24, 42), (52, 58, 72), (138, 144, 156), (214, 205, 182)
GREEN, BLUE, ORG, YEL, RED, PINK = (92, 176, 74), (64, 150, 232), (245, 138, 50), (250, 200, 40), (228, 84, 84), (240, 100, 150)
F1, F2 = os.environ.get("EXPLAIN_FONTS", "C:/Windows/Fonts/BIZ-UDGothicB.ttc,C:/Windows/Fonts/UDDigiKyokashoN-B.ttc").split(","); FC = {}
FACE = [((1, 0, 0), (1, 2, 6, 5), .80), ((-1, 0, 0), (0, 3, 7, 4), .80), ((0, 1, 0), (3, 2, 6, 7), .62), ((0, -1, 0), (0, 1, 5, 4), .62), ((0, 0, 1), (4, 5, 6, 7), 1.0), ((0, 0, -1), (0, 1, 2, 3), .4)]
CORN = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], float); BLOCK = np.array([[0, 0, 1], [1, 0, 1], [0, 1, 0], [1, 1, 0]])
clamp = lambda x: max(0., min(1., x)); ease = lambda x: (lambda c: c * c * (3 - 2 * c))(clamp(x)); D = {}


def font(s, f=F1):
    return FC.setdefault((s, f), ImageFont.truetype(f, int(s), index=1 if f == F1 and f.endswith("ttc") else 0))


class C:
    """絵の部分。座標は 1280 × 586 のマス目で書き、2 倍の大きさで描いてから縮める"""
    def __init__(s, bg=PAPER):
        s.bg = bg; s.im = Image.new("RGB", (W * SS, SH * SS), bg); s.d = ImageDraw.Draw(s.im)

    def t(s, x, y, w, size=30, c=None, m="mm", f=F1):
        s.d.multiline_text((x * SS, y * SS), w, font=font(size * SS, f), fill=c or (INK if s.bg == PAPER else (240, 244, 255)), anchor=m, align="center", spacing=size * .5 * SS, stroke_width=round(size * SS * .028) if f == F2 and "Klee" in f else 0)      # Klee One は、もとの字体（UD デジタル 教科書体の太字）より細いので太らせる

    def r(s, x0, y0, x1, y1, fill=None, line=None, w=3, rad=14):
        s.d.rounded_rectangle([x0 * SS, y0 * SS, x1 * SS, y1 * SS], rad * SS, fill=fill, outline=line, width=int(w * SS) if line else 0)

    def o(s, x, y, r, fill=None, line=None, w=3):
        s.d.ellipse([(x - r) * SS, (y - r) * SS, (x + r) * SS, (y + r) * SS], fill=fill, outline=line, width=int(w * SS) if line else 0)

    def l(s, p, c=GRAY, w=3):
        s.d.line([(x * SS, y * SS) for x, y in p], fill=c, width=int(w * SS), joint="curve")

    def arrow(s, x0, y0, x1, y1, c=GRAY, w=6):
        a = math.atan2(y1 - y0, x1 - x0); h = 4 * w; s.l([(x0, y0), (x1 - h * .7 * math.cos(a), y1 - h * .7 * math.sin(a))], c, w); s.d.polygon([(x1 * SS, y1 * SS)] + [((x1 - h * math.cos(a + k)) * SS, (y1 - h * math.sin(a + k)) * SS) for k in (.45, -.45)], fill=c)

    def cubes(s, cells, cols, cam, at=(600, 300), guides=(), labels=()):
        c0, az, el, sc = cam; sc *= SS; ca, sa, ce, se = math.cos(az), math.sin(az), math.cos(el), math.sin(el); right, up, to = np.array([-sa, ca, 0]), np.array([-se * ca, -se * sa, ce]), np.array([ce * ca, ce * sa, se]); c0 = np.asarray(c0, float)
        pr = lambda p: np.stack([(np.asarray(p, float) - c0) @ right * sc + at[0] * SS, at[1] * SS - (np.asarray(p, float) - c0) @ up * sc], -1)
        for a, b, col in guides:
            q = pr([a, b]); s.d.line([tuple(q[0]), tuple(q[1])], fill=col, width=2 * SS)
        if len(cells):
            cells = np.asarray(cells); I = {tuple(x) for x in cells.round(3).tolist()}; vis = [f for f in FACE if np.dot(f[0], to) > 0]; pts = pr(cells[:, None] + CORN[None])
            for i in np.argsort(cells @ to):
                x, y, z = cells[i].round(3).tolist(); q = pts[i]; col = cols[i] if isinstance(cols, list) else cols
                for n, ix, k in vis:
                    if (x + n[0], y + n[1], z + n[2]) not in I:
                        s.d.polygon([tuple(q[j]) for j in ix], fill=tuple(int(v * k) for v in col), outline=tuple(int(v * k * .65) for v in col) if sc > 3 * SS else None)
        for p, w, col in labels:
            q = pr(p); s.d.text(tuple(q), w, font=font(24 * SS), fill=col, anchor="lm")

    def clip(s, box, *a):
        """箱（左上 x, y、右下 x, y）の中だけに cubes を描く。箱の線は、あとから上に引き直す"""
        k = s.im.copy(); s.cubes(*a); m = Image.new("L", s.im.size, 0); ImageDraw.Draw(m).rounded_rectangle([v * SS for v in box], 14 * SS, fill=255); s.im = Image.composite(s.im, k, m); s.d = ImageDraw.Draw(s.im); s.r(*box, None, LINE)

    def grid(s, x, y, n, m, u, live=(), marks={}, hi=None, col=GREEN):
        """左上 (x, y)、横 n × 縦 m、1 マス u。marks：マス → (字, 色)"""
        s.d.rectangle([x * SS, y * SS, (x + n * u) * SS, (y + m * u) * SS], fill=(255, 255, 255))
        for i, j in live:
            if 0 <= i < n and 0 <= j < m:
                s.d.rectangle([(x + i * u) * SS, (y + j * u) * SS, (x + i * u + u) * SS, (y + j * u + u) * SS], fill=col)
        for i in range(n + 1):
            s.l([(x + i * u, y), (x + i * u, y + m * u)], LINE, 1.5)
        for j in range(m + 1):
            s.l([(x, y + j * u), (x + n * u, y + j * u)], LINE, 1.5)
        for (i, j), (w, c) in marks.items():
            s.t(x + i * u + u / 2, y + j * u + u / 2, w, u * .5, c)
        if hi:
            i, j = hi; s.r(x + i * u - 3, y + j * u - 3, x + i * u + u + 3, y + j * u + u + 3, None, RED, 6, 6)


def life(c):
    n = {}
    for x, y in c:
        for a in (-1, 0, 1):
            for b in (-1, 0, 1):
                if a or b:
                    n[x + a, y + b] = n.get((x + a, y + b), 0) + 1
    return {p for p, k in n.items() if k == 3 or k == 2 and p in c}


def hist(c, n):
    h = [set(map(tuple, c))]
    for _ in range(n):
        h.append(life(h[-1]))
    return h


NB = [(0, 0), (1, 0), (2, 0), (2, 1), (2, 2), (1, 2), (0, 2), (0, 1)]; L3 = [(1, 2), (2, 2), (3, 2)]
HS = hist([tuple(x) for x in np.argwhere(np.random.default_rng(12).random((40, 17)) < .3).tolist()], 70); HG = hist([(1, 0), (2, 1), (0, 2), (1, 2), (2, 2)], 60)


# ---- 平らな世界
def soup(c, a, u, t):
    h = HS[min(int(u * 68), 68)]; c.grid(40, 40, 39, 16, 30, h)
    if u < .2:
        c.r(295, 200, 955, 360, (255, 255, 255), GREEN, 5); c.t(625, 280, "ライフゲーム", 80, GREEN, f=F2)
    elif u < .5:
        c.r(365, 220, 885, 350, (255, 255, 255), GREEN, 5); c.t(625, 285, "1970年　ジョン・コンウェイ", 36)


def alive(c, a, u, t):
    c.grid(170, 160, 3, 3, 90, [(1, 1)]); c.grid(650, 160, 3, 3, 90, []); c.t(305, 500, "ぬってある\n＝ 生きている", 36, GREEN); c.t(785, 500, "空いている\n＝ 死んでいる", 36, GRAY)


def eight(c, a, u, t):
    k = int(clamp(u * 1.5) * 8.99); c.grid(400, 90, 3, 3, 130, [(1, 1)], {NB[i]: (str(i + 1), ORG) for i in range(k)}); c.t(595, 530, "まわりの 8マスを数える", 38)


def small(c, y, items):
    for i, (n, me, w, col) in enumerate(items):
        x = 90 + i * 330; b = [(0, 0), (2, 0), (1, 2), (0, 2), (2, 2), (0, 1), (2, 1), (1, 0)][:n]; c.grid(x, y, 3, 3, 72, b + ([(1, 1)] if me else []), hi=(1, 1)); c.t(x + 108, y + 278, w, 30, col)


def survive(c, a, u, t):
    c.t(550, 60, "① 生きているマス", 42); small(c, 140, [(2, 1, "まわりに2個\n生き残る", GREEN), (3, 1, "まわりに3個\n生き残る", GREEN)]); c.t(880, 250, "2個か3個で\n生き残る", 44, GREEN, f=F2)


def die(c, a, u, t):
    c.t(528, 60, "① 生きているマス", 42); small(c, 140, [(1, 1, "1個以下\nさびしくて消える", RED), (3, 1, "2個か3個\n生き残る", GREEN), (5, 1, "4個以上\nぎゅうぎゅうで消える", RED)])


def birth(c, a, u, t):
    c.t(509, 60, "② 空いているマス", 42); small(c, 150, [(3, u > .55, "まわりに3個", INK)]); c.arrow(330, 255, 460, 255, GREEN, 9); c.t(720, 250, "ちょうど3個なら\n新しく生まれる", 52, GREEN, f=F2)


def rules(c, a, u, t):
    c.t(600, 60, "ルールは これだけ", 46, f=F2); c.r(110, 120, 1090, 250, (255, 255, 255), GREEN, 5); c.t(600, 185, "生きているマス：まわりが 2個か3個 なら生き残る", 34); c.r(110, 280, 1090, 410, (255, 255, 255), BLUE, 5); c.t(600, 345, "空いているマス：まわりが 3個 なら生まれる", 34); c.t(600, 490, "全部のマスで いっせいに → 1世代", 40, ORG)


def cnt(p, live):
    return sum(max(abs(p[0] - x), abs(p[1] - y)) == 1 for x, y in live)


def line3(c, a, u, t, hi=None, say="次は どうなる？", col=INK):
    m = {hi: (str(cnt(hi, L3)), RED)} if hi else {}; c.grid(150, 50, 5, 5, 96, L3, {}, hi); c.t(860, 260, say, 44, col, f=F2)
    if hi:
        i, j = hi; c.t(860, 130, f"まわりに {cnt(hi, L3)}個", 48, RED)
        for x, y in L3:
            if (x, y) != hi and max(abs(x - i), abs(y - j)) == 1:
                c.o(150 + x * 96 + 48, 50 + y * 96 + 48, 24, None, (255, 255, 255), 7)


def line3_end(c, a, u, t):
    line3(c, a, u, t, (3, 2) if u < .65 else (1, 2), "少ないので 消える", RED)


def line3_mid(c, a, u, t):
    line3(c, a, u, t, (2, 2), "生き残る", GREEN)


def line3_up(c, a, u, t):
    line3(c, a, u, t, (2, 1) if u < .7 else (2, 3), "新しく 生まれる", GREEN)


def blink(c, a, u, t):
    k = int(t / .8) % 2; c.grid(150, 50, 5, 5, 96, [(2, 1), (2, 2), (2, 3)] if k else L3); c.t(860, 260, "パタパタ\nくり返す", 56, GREEN, f=F2)


def block2(c, a, u, t):
    c.grid(150, 50, 5, 5, 96, [(2, 2), (3, 2), (2, 3), (3, 3)]); c.t(860, 260, "動かない\nブロック", 56, GREEN, f=F2)


def glider(c, a, u, t):
    k = int(u * 44); c.grid(40, 40, 26, 13, 39, [(x + 1, y) for x, y in HG[k]], col=GREEN); c.t(1168, 90, "グライダー", 30, GREEN, f=F2)
    if a and a[0] >= .45:
        c.r(560, 60, 1040, 150, (255, 255, 255), ORG, 4); c.t(800, 105, "消える＋となりに生まれる", 32, ORG)


def word_ship(c, a, u, t):
    c.grid(60, 60, 9, 9, 50, [(x % 9, y % 9) for x, y in HG[int(t * 6) % 24 + 1]]); c.t(810, 200, "宇宙船", 100, BLUE, f=F2); c.t(810, 320, "形を保って進むもの", 38)


# ---- 3 次元
def cube26(c, a, u, t):
    P = np.array([[x, y, z] for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1)], float); az = .5 + .15 * math.sin(t * .6)
    if a and a[0] >= .4:
        g = 1 + .75 * ease((u - .4) * 3); c.cubes(P * g, [GREEN if not p.any() else (170, 205, 240) for p in P], ([.5, .5, .5], az, .45, 62), (430, 300)); c.t(900, 220, "まわりは", 40); c.t(900, 310, "26マス", 84, BLUE, f=F2)
    else:
        q = P[P[:, 2] == 0]; k = ease(u * 4); c.cubes(q, [GREEN if not p.any() else (170, 205, 240) for p in q], ([.5, .5, .5], az, 1.45 - .95 * k, 90), (640, 300)); c.t(640, 60, "平らな世界から、高さのある世界へ", 40)


def explode(c, a, u, t):
    i = 13 if a and a[0] == 1 else int(u * 13.9); x = D["explode"][i]; b = [(0, 0, 0), (20, 0, 0), (20, 20, 0), (0, 20, 0)]; G = [(b[k], b[(k + 1) % 4], GRAY) for k in range(4)] + [(np.add(b[k], (0, 0, 20)), np.add(b[(k + 1) % 4], (0, 0, 20)), GRAY) for k in range(4)] + [(b[k], np.add(b[k], (0, 0, 20)), GRAY) for k in range(4)]
    c.cubes(x, PINK, ((10, 10, 10), .55, .42, 15), (440, 310), G); c.t(920, 140, f"第{i}世代", 36, GRAY); c.t(920, 200, f"{len(x)}個", 56, PINK); c.t(920, 330, "3次元に\nちょうどいいルールは？" if a and a[0] == 1 else "増えすぎ！", 40, INK, f=F2)


def rule365(c, a, u, t):
    c.t(600, 56, "今日のルール（まわり26マスを数える）", 38); c.r(110, 120, 1090, 250, (255, 255, 255), GREEN, 5); c.t(600, 185, "生きているマス：3個か6個 なら生き残る", 38); c.r(110, 290, 1090, 420, (255, 255, 255), BLUE, 5); c.t(600, 355, "空いているマス：5個 なら生まれる", 38); c.t(600, 500, "数えるだけ、は同じ", 36, ORG, f=F2)


STORY = ["", "雑誌のプログラムを\n書き写して動かす", "3次元にして\n新しい宇宙船をさがす", "先に見つかった形を調べて\nパソコンにさがしてもらう", "宇宙船を撃つ\n「銃」をさがす"]


def story(c, a, u, t):
    k = a[0]; c.t(575, 50, "見つけるまで", 44, GREEN, f=F2)
    for i in range(1, 5):
        x, y = 80 + (i - 1) % 2 * 510, 105 + (i - 1) // 2 * 215; on = i == k; c.r(x, y, x + 480, y + 190, (255, 255, 255) if i <= k or not k else (246, 240, 224), GREEN if on else LINE, 7 if on else 3); c.o(x + 44, y + 44, 24, GREEN if i <= k else LINE); c.t(x + 44, y + 44, str(i), 28, (255, 255, 255)); c.t(x + 255, y + 100, STORY[i], 30, INK if i <= k else GRAY)


def newship(c, a, u, t):
    c.t(545, 45, "見つかった 新しい宇宙船 4つ", 40, GREEN, f=F2); az, el = .7, .45; R = np.array([[-math.sin(az), math.cos(az), 0], [-math.sin(el) * math.cos(az), -math.sin(el) * math.sin(az), math.cos(el)]])
    for i, (r, h) in enumerate(D["new"]):
        x = h[int(t * 7) % len(h)]; m = np.concatenate(h); q = np.concatenate([m, m + 1]) @ R.T; lo, hi = q.min(0) - 1, q.max(0) + 1; v = np.linalg.lstsq(R, (lo + hi) / 2, rcond=None)[0]      # 動きの全体が枠に収まる大きさと、まん中
        X, Y = 60 + i % 2 * 500, 85 + i // 2 * 240; c.clip((X, Y, X + 470, Y + 225), x, [BLUE, ORG, GREEN, PINK][i], (v, az, el, min(13, 450 / (hi - lo)[0], 209 / (hi - lo)[1])), (X + 235, Y + 112))


def random3d(c, a, u, t):
    c.t(560, 40, "でたらめな形から始めると…", 36)
    for i, h in enumerate(D["random"]):
        x, y = 60 + i % 3 * 340, 75 + i // 3 * 250; k = min(int(u ** 2 * 60), 59); e = h[k]; e = e[(np.abs(e - 4) < 13).all(1)] if len(e) else e; c.r(x, y, x + 320, y + 235, (255, 255, 255), LINE); c.clip((x, y, x + 320, y + 235), e, [BLUE, ORG, GREEN, PINK, YEL, RED][i], ((4, 4, 4), .6, .45, 8), (x + 160, y + 120))
        if not len(h[k]):
            c.t(x + 160, y + 120, "消えた", 34, GRAY)


def gun_far(c, a, u, t):
    e = D["gun_far"][int(t * 14) % 96]; f = np.abs(e[:, 1]) > 14; y = e[:, 1].max(); c.cubes(e, [BLUE if q else (200, 205, 220) for q in f], ((0, 0, 0), .12, .25, 2.3), (640, 250)); c.t(640, 60, "宇宙船を撃ち続ける「銃」" if not a else "212個 → 58個 まで小さくできた", 42, YEL if c.bg != PAPER else INK, f=F2); c.t(640, 420, "まん中が銃。左右へ撃っている", 28, (176, 188, 214))


def gun(c, a, u, t):
    e = D["gun"][min(int(u * 239), 239)]; f = e[:, 1] > 14; c.cubes(e, [(90, 175, 255) if q else (190, 196, 212) for q in f], ((0, 72, 0), .3, .3, 6.4), (640, 290)); c.t(155, 455, "銃", 34, (190, 196, 212)); c.t(700, 455, "宇宙船 →", 34, (90, 175, 255))


def ship20(c, a, u, t):
    k = min(int(u * 1.15 * 40), 40); e = D["ship"][k]; g = [((3, 15 * i, -6), (3, 15 * (i + 1), -6), GRAY) for i in range(-1, 4)] + [((3, 15 * i, -7), (3, 15 * i, -4), GRAY) for i in range(4)]; c.cubes(e, (90, 175, 255), ((3, 20, 0), .08, .2, 16), (640, 300), g, [((3, 15 * i - .8, -9), f"{15 * i}", (176, 188, 214)) for i in range(3)]); c.t(640, 60, f"第{k}世代", 44, YEL); c.t(640, 525, "20世代で 15マス進んで、同じ形にもどる", 32)


# ---- コンピューターの部品
def need(c, a, u, t):
    k = a[0]; c.t(600, 60, "コンピューターに必要なもの", 44, f=F2)
    for i, (w, x, y, col) in enumerate([("信号", "情報を運ぶ", "宇宙船の行列", BLUE), ("判断", "もし〜なら、こうする", "宇宙船どうしの衝突", ORG), ("記憶", "数を覚えておく", "ブロックの高さ", YEL)]):
        p = 60 + i * 370; on = k in (0, 4) or k == i + 1; c.r(p, 120, p + 340, 400, (255, 255, 255), col if on else LINE, 7 if on else 3); c.t(p + 170, 200, w, 64, col if on else GRAY, f=F2); c.t(p + 170, 285, x, 28, INK if on else GRAY)
        if k == 4:
            c.t(p + 170, 350, y, 30, col)


BITS = [1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 1, 0, 1]


def signal(c, a, u, t):
    c.l([(60, 250), (1140, 250)], LINE, 4); x0 = t * 60
    for i, b in enumerate(BITS * 4):
        x = 960 - i * 130 + x0 - 130 * 3
        if 60 < x < 1130:
            if b:
                c.o(x, 250, 34, BLUE); c.d.polygon([((x + 30) * SS, 226 * SS), ((x + 54) * SS, 250 * SS), ((x + 30) * SS, 274 * SS)], fill=BLUE)
            else:
                c.o(x, 250, 34, None, LINE, 4)
            c.t(x, 360, str(b), 56, BLUE if b else GRAY)
    c.t(600, 90, "来たら「1」　来なかったら「0」", 44, f=F2); c.t(600, 470, "→ 進む向き", 28, GRAY)


def not_(c, a, u, t):
    e, col, cam = D["not"][min(int(u * 472), 472)]; c.cubes(e, [tuple(x) for x in col], (cam[0], cam[1], cam[2], 4.0), (600, 290)); c.t(180, 60, "青：来たり来なかったり", 26, (90, 175, 255)); c.t(180, 100, "オレンジ：いつも撃つ", 26, (255, 150, 60))


def nottable(c, a, u, t):
    c.t(575, 60, "「反対にする」判断", 44, f=F2)
    for i, (x, y) in enumerate([("青が来た", "オレンジは 消える"), ("青が来ない", "オレンジは 通り抜ける")]):
        p = 130 + i * 160; c.r(110, p, 1040, p + 130, (255, 255, 255), LINE); c.t(300, p + 65, x, 40, BLUE); c.arrow(480, p + 65, 580, p + 65, GRAY, 8); c.t(810, p + 65, y, 38, ORG)


def still(c, a, u, t):
    c.cubes(BLOCK, YEL, ((1, 1, 1), .5 + t * .25, .4, 90), (430, 300)); c.t(850, 260, "4マスだけの\n動かないブロック", 42, YEL, f=F2)


def ruler(c, n, cells, cols, az=.4, sc=15.5, at=(440, 300)):
    r = np.array([-math.sin(az), math.cos(az), 0]); g, l = [], []
    for v in range(3):
        p = np.array([1, 1, 15 * v + .5]); g.append((p - r * 9, p + r * 9, (110, 122, 156))); l.append((p + r * 11, str(v), YEL if v == n else (150, 160, 190)))
    c.cubes(cells, cols, ((1, 1, 14), az, .16, sc), at, g, l)


def lift(c, a, u, t):
    n = 1 if a and a[0] == 1 else min(int(u * 4), 2) if u > .2 else 0; z = 15 * n; ruler(c, n, BLOCK + [0, 0, z], YEL); c.t(860, 180, "高さで 数を表す", 40, f=F2); c.t(860, 310, str(n), 130, YEL)


def paint(c, n):
    s = np.zeros(len(c), bool)
    for v in range(4):
        m = np.isin(c @ [1, 100, 10000], (BLOCK + [0, 0, 15 * v]) @ [1, 100, 10000]) & (np.abs(c[:, :2]) < 2).all(1); w = (np.abs(c[:, :2]) <= 4).all(1) & (np.abs(c[:, 2] - 15 * v) <= 4); s |= m if m.sum() == 4 and w.sum() == 4 else False
    return [YEL if x else ORG for x in s]


def close(c, key, u, full, n0, n1):
    h = D[key]; i = min(int(u * 1.08 * len(h)), len(h) - 1); g, k, x = h[i]; x = x[x[:, 2] > -34]; col = paint(x, n1); end = u > .93 or k == full and YEL in col; n = n1 if end else n0; ruler(c, n if end or k == 0 else -1, x, paint(x, n)); c.t(860, 130, "1を引く" if key == "minus" else "1を足す", 48, ORG, f=F2); c.t(860, 230, f"{k} / {full} 隻目", 44); c.t(860, 330, f"{n0} → {n1}" if end else f"{n0} → ？", 60, YEL)


def minus(c, a, u, t):
    close(c, "minus", u, 2, 1, 0)


def plus(c, a, u, t):
    close(c, "plus", u, 22, 1, 2)


def test(c, n, u):
    e = D[f"test{n}"]; e = e[min(int(u * len(e)), len(e) - 1)]; m = (np.abs(e[:, :2] - [2, 3]) < 3).all(1) & (np.abs(e[:, 2] - 15 * n - 1.5) < 2); m = m if m.sum() == 4 else np.zeros(len(e), bool); az = 1.25; r = np.array([-math.sin(az), math.cos(az), 0]); p = np.array([2, 3, 1.]); g = [(p + [0, 0, 15 * v] - r * 10, p + [0, 0, 15 * v] + r * 10, (90, 102, 136)) for v in (0, 1)]
    c.cubes(e, [YEL if q else (90, 175, 255) for q in m], ((2, 5, 8), az, .2, 13), (620, 290), g, [(p + [0, 0, 15 * v] + r * 11.5, str(v), YEL if v == n else (150, 160, 190)) for v in (0, 1)]); c.t(640, 55, f"ブロックの高さは {n}", 36, YEL, f=F2)
    if u > .8:
        c.t(640, 520, "通り抜けた → 0ではない" if n else "ぶつかって消えた → 0だ！", 42, (120, 230, 150) if n else (255, 130, 130))


def test1(c, a, u, t):
    test(c, 1, u)


def test0(c, a, u, t):
    test(c, 0, u)


# ---- 1 + 1
STEP = ["Aは空っぽ？", "Aから1個取る", "Bに1個足す"]


def flow(c, on, y=52, end=False):
    for i, w in enumerate(STEP):
        x = 50 + i * 300; c.r(x, y, x + 250, y + 66, YEL if i == on else (255, 255, 255), INK if i == on else LINE, 4); c.t(x + 125, y + 33, w, 28, INK)
        if i < 2:
            c.arrow(x + 252, y + 33, x + 298, y + 33, GRAY, 5)
    c.l([(775, y + 68), (775, y + 92), (175, y + 92)], GRAY, 4); c.arrow(175, y + 92, 175, y + 68, GRAY, 4); c.t(475, y + 108, "もう1回", 20, GRAY); c.r(960, y, 1160, y + 66, GREEN if end else (255, 255, 255), INK if end else LINE, 4); c.t(1060, y + 33, "0なら終わり", 27, (255, 255, 255) if end else GRAY)


def dish(c, x, y, n, w, hl=False):
    c.d.ellipse([(x - 150) * SS, (y - 10) * SS, (x + 150) * SS, (y + 60) * SS], fill=(255, 255, 255), outline=ORG if hl else GRAY, width=(6 if hl else 3) * SS); c.t(x, y + 90, w, 40)
    for i in range(n):
        candy_(c, x + (i - (n - 1) / 2) * 80, y - 5)


def candy_(c, x, y):
    for s in (-1, 1):
        c.d.polygon([(x * SS + s * 24 * SS, y * SS), (x * SS + s * 48 * SS, (y - 17) * SS), (x * SS + s * 48 * SS, (y + 17) * SS)], fill=(255, 170, 190))
    c.o(x, y, 28, PINK, (200, 60, 110), 3); c.d.arc([(x - 16) * SS, (y - 18) * SS, (x + 14) * SS, (y + 12) * SS], 180, 270, fill=(255, 255, 255), width=5 * SS)


def candy(c, a, u, t):
    k = a[0]; flow(c, {1: int(u * 3.5) % 3 if u < .9 else None, 2: 0, 3: 1, 4: 2, 5: 0}.get(k), end=k >= 5 and (k == 6 or u > .6)); A = 1 if k <= 2 else 0; B = 2 if k >= 5 or k == 4 and u > .7 else 1; dish(c, 340, 400, A, "お皿A", k in (2, 5)); dish(c, 870, 400, B, "お皿B", k == 6)
    if k == 3:
        v = ease(u * 1.6); candy_(c, 340 + 265 * v, 395 - 150 * v)
    if k == 4 and u <= .7:
        v = ease(u / .7); candy_(c, 605 + 265 * v, 245 + 150 * v)
    if k in (2, 5) and u > .55:
        c.t(340, 240, "1個ある！" if k == 2 else "空っぽ！", 38, ORG)
    if k == 6:
        c.t(605, 250, "1 + 1 = 2", 70, GREEN, f=F2)


def candy2(c, a, u, t):
    c.t(555, 60, "数が変わっても、手順は同じ", 44, f=F2)
    for i, (x, y) in enumerate([("1 + 1", "1回"), ("2 + 1", "2回"), ("100 + 1", "100回")]):
        p = 130 + i * 130; c.r(110, p, 1000, p + 110, (255, 255, 255), LINE); c.t(320, p + 55, x, 50); c.arrow(520, p + 55, 620, p + 55, GRAY, 8); c.t(800, p + 55, y + " くり返す", 42, ORG)


def three(c, a, u, t):
    c.t(570, 70, "この機械にできること", 44, f=F2)
    for i, (w, x) in enumerate([("＋1", "1を足す"), ("−1", "1を引く"), ("0？", "0か調べる")]):
        p = 60 + i * 350; c.r(p, 140, p + 320, 380, (255, 255, 255), [GREEN, ORG, BLUE][i], 6); c.t(p + 160, 225, w, 84, [GREEN, ORG, BLUE][i]); c.t(p + 160, 325, x, 34)
    if u > .5:
        c.t(570, 470, "「足し算」のボタンはない！", 44, RED)


# ---- 機械の全体
WC = np.array([(110, 122, 154), (90, 175, 255), (90, 175, 255), (255, 150, 60)], np.uint8)


def cls_col():
    return np.array([(74, 176, 255), (112, 124, 156), (255, 150, 60), (255, 92, 138), (150, 158, 178)], np.uint8)


def plot(c, i, only=None, zoom=1., at=None):
    g, q, k = D["whole"][i]; col = cls_col().astype(float); dim = np.array([only is None or j == only for j in range(5)]); col[~dim] = col[~dim] * .22 + np.array(DARK) * .78; q = (q - (460, 400)) * (.93, .93) + (440, 296)
    if zoom > 1:
        q = (q - at) * zoom + np.array([480, 290]) * ease((zoom - 1) / 6) + np.asarray(at) * (1 - ease((zoom - 1) / 6))
    a = np.asarray(c.im).copy(); p = (q * SS).round().astype(int); r = max(2, int(.32 * SS * zoom)); o = np.lexsort((dim[k], k != 1)); m = (p[:, 0] > 0) & (p[:, 0] < (890 if zoom == 1 else 1270) * SS) & (p[:, 1] > 0) & (p[:, 1] < SH * SS - r)
    for j in o[m[o]]:
        x, y = p[j]; w = r + (k[j] not in (1, 4) and zoom == 1); a[y:y + w, x:x + w] = col[k[j]]
    c.im = Image.fromarray(a); c.d = ImageDraw.Draw(c.im); return g


def bases():
    return (D["base"] - (460, 400)) * .93 + (440, 296)


def whole(c, a, u, t):
    n = len(D["whole"]); i = min(int(u * n), n - 1); g = plot(c, i); A, B = [x for x in D["counts"] if x[0] <= g][-1][1:]; stop = g >= 230784; s = 0 if g < 50000 else 1 if g < 97200 else 2 if g < 160800 else 0
    for (x, y), w in zip(bases(), "AB"):
        c.o(x, y, 10, None, YEL, 3); c.t(x + 24, y, w, 24, YEL)
    if a and a != (0, .12) and a != (.12, .2):
        for j, w in enumerate(["Aは0？", "Aから1を引く", "Bに1を足す"]):
            on = j == s and not stop; c.r(920, 40 + j * 62, 1240, 92 + j * 62, YEL if on else (36, 44, 70), None, rad=10); c.t(1080, 66 + j * 62, w, 28, INK if on else (150, 160, 190))
        c.r(920, 226, 1240, 278, (90, 200, 110) if stop else (36, 44, 70), None, rad=10); c.t(1080, 252, "0なら 止まる", 28, INK if stop else (150, 160, 190))
        for x, w, v in ((1000, "A", A), (1160, "B", B)):
            c.t(x, 320, w, 32); c.t(x, 385, str(v), 76, YEL)
    c.t(30, 28, f"第{g:,}世代", 24, (176, 188, 214), "lm")


def whole_c(c, a, u, t):
    k = a[0]; plot(c, 100 + int(t * 10) % 60, {0: None, 1: 0, 2: 1, 3: 2, 4: 9}[k])
    if k in (0, 4):
        for (x, y), w in zip(bases(), "AB"):
            c.o(x, y, 12 + (4 * math.sin(t * 5) if k == 4 else 0), None, YEL, 4); c.t(x + 28, y, w, 28, YEL)
    c.t(1070, 250, ["これが\n機械の全体", "青\n判断する行列", "灰色\n信号を運ぶ行列", "オレンジ\nブロックに当てる行列", "黄色い丸\n数を覚えるブロック"][k], 32, [(240, 244, 255), (90, 175, 255), (170, 180, 210), (255, 150, 60), YEL][k], f=F2)


def zoom(c, a, u, t):
    z = 1 + 25 * ease(clamp(u * 1.6 - .25)); g, q, k = D["whole"][100]; q = (q[k == 0] - (460, 400)) * .93 + (440, 296)
    if "zp" not in D:
        d = np.linalg.norm(q - (330, 330), axis=1); D["zp"] = q[d.argmin()]
    plot(c, 100 + int(t * 4) % 60, None, z, D["zp"])
    if z > 20:
        c.r(260, 30, 940, 100, (36, 44, 70), None); c.t(600, 65, "線の正体は、宇宙船の行列", 40, YEL, f=F2)


def answer(c, a, u, t):
    k = ease(t * 1.5); c.t(640, 230, "1 + 1 = 2", 60 + 90 * k, GREEN, f=F2); r = np.random.default_rng(3)
    for i in range(46):
        x, y, v = r.random(3); p = (y + t * (.12 + .12 * v)) % 1; c.r(x * 1240, p * 600 - 10, x * 1240 + 14, p * 600 + 8, [GREEN, BLUE, ORG, YEL, PINK][i % 5], rad=4)
    c.t(640, 430, "まわりの数を数えるだけで、計算できた！", 36)


# ---- まとめ
def bug(c, a, u, t):
    k = a[0]; c.t(540, 60, ["本当に正しい？", "最初の設計の まちがい", "いつも「0だ」と答える機械", "全体を動かして 見つかった", "直して、1隻ずつ 確かめた"][k], 46, RED if k in (1, 2) else GREEN if k == 4 else INK, f=F2)
    if k in (1, 2, 3):
        for y, col in ((190, GRAY), (250, BLUE)):
            c.l([(80, y), (1000, y)], LINE, 3)
            for i in range(9):
                x = (i * 120 + t * 90) % 1080 + 40
                if x < 1000 and not (col == BLUE and x > 520):
                    c.o(x, y, 20, col)
        c.t(560, 250, "×", 70, RED); c.t(230, 330, "調べる宇宙船（青）", 28, BLUE); c.t(230, 140, "となりの行列（灰色）", 28, GRAY); c.t(780, 330, "近すぎて消えてしまう", 34, RED)
        if k == 2:
            c.t(540, 450, "数が 1 でも 2 でも「0だ」", 42)
    elif k == 0:
        c.t(540, 300, "？", 260, ORG, f=F2)
    else:
        for i in range(24):
            x, y = 88 + i % 8 * 115, 160 + i // 8 * 105; c.r(x, y, x + 100, y + 90, (255, 255, 255), LINE); c.o(x + 36, y + 45, 20, BLUE)
            if i < u * 30:
                c.l([(x + 58, y + 46), (x + 70, y + 60), (x + 90, y + 28)], GREEN, 7)


def run21(c, a, u, t):
    s = [(2, 1), (1, 1), (1, 2), (0, 2), (0, 3)]; c.t(555, 60, "2 + 1 も 3 + 2 も 計算できた", 46, GREEN, f=F2); k = min(int(u * 7), 4)
    for i, (x, y) in enumerate(s[:k + 1]):
        p = 50 + i * 210; c.r(p, 170, p + 170, 380, (255, 255, 255), GREEN if i == 4 else LINE, 6 if i == 4 else 3); c.t(p + 85, 230, f"A {x}", 46); c.t(p + 85, 315, f"B {y}", 46, GREEN if i == 4 else INK)
        if i < k:
            c.arrow(p + 172, 275, p + 208, 275, GRAY, 5)


def mean(c, a, u, t):
    k = a[0]
    if k == 0:
        c.t(550, 270, "電卓のほうが早い？", 64, f=F2)
    elif k == 1:
        c.t(550, 60, "3つを 組み合わせると…", 44, f=F2)
        for i, w in enumerate(["足す", "引く", "0か調べる"]):
            c.r(70 + i * 330, 130, 370 + i * 330, 240, (255, 255, 255), [GREEN, ORG, BLUE][i], 6); c.t(220 + i * 330, 185, w, 42, [GREEN, ORG, BLUE][i])
        c.arrow(550, 260, 550, 340, GRAY, 10); c.t(550, 410, "コンピューターにできる計算は\n原理的には 何でもできる", 42, RED, f=F2)
    elif k == 2:
        c.t(550, 210, "チューリング完全", 90, RED, f=F2); c.t(550, 340, "平らなライフゲームでは、昔から知られている", 34)
    else:
        for i, (w, s) in enumerate([("部品を見つける", 1), ("1 + 1 を動かす", 1), ("証明の文章を書く", 1), ("まちがいがないか確かめる", 0)]):
            y = 70 + i * 115; c.r(125, y, 975, y + 95, (255, 255, 255), GREEN if s else ORG, 4); c.t(535, y + 47, w, 38); c.t(875, y + 47, "できた" if s else "いまここ", 30, GREEN if s else ORG)


def sum_(c, a, u, t):
    if a[0] == 0:
        c.t(547, 200, "ルールは", 48); c.t(547, 310, "まわりの数を 数えるだけ", 70, GREEN, f=F2)
    else:
        for i, w in enumerate(["数える", "宇宙船と銃", "判断と記憶", "計算！"]):
            x, y = 60 + i * 250, 400 - i * 85; c.r(x, y, x + 225, y + 100, (255, 255, 255), [GREEN, BLUE, ORG, PINK][i], 6); c.t(x + 112, y + 50, w, 36, [GREEN, BLUE, ORG, PINK][i])


def title(c, a, u, t):
    c.t(640, 190, "まわりの数を 数えるだけで", 46); c.t(640, 310, "1 + 1 = 2", 130, GREEN, f=F2); c.t(640, 440, "3次元ライフゲームの コンピューター", 40, BLUE)


def end(c, a, u, t):
    c.t(640, 180, "ありがとうなのだ！", 84, GREEN, f=F2); c.t(640, 370, "声　VOICEVOX:ずんだもん　VOICEVOX:四国めたん　　立ち絵　坂本アヒル\n曲　フィンランド民謡「イエヴァン・ポルカ」（編曲はこの動画のもの）\n3次元の場面　本物の計算の記録　ルール 3,6/5（B5/S36）" + ("\n2倍・写す・掛け算・万能計算機の場面　回路の計算から描いた絵\n万能計算機のもと　I. Korec (1996)" if FULL else ""), 27, GRAY)


SHIFT = dict(soup=15, alive=95, eight=45, survive=90, die=112, birth=131, rules=40, line3=47, line3_end=47, line3_mid=47, line3_up=47, blink=47, block2=47, word_ship=120, rule365=40, story=65, newship=95, random3d=80,
             need=40, nottable=65, candy=35, candy2=85, three=70, bug=100, run21=85, mean=90, sum=93)      # 絵のまん中を、枠のまん中（640）に合わせるために右へずらす量
SPACE = {"gun", "gun_far", "ship20", "not", "still", "lift", "minus", "plus", "test0", "test1", "whole", "whole_c", "zoom"}
PIC = {k.rstrip("_"): v for k, v in list(globals().items()) if callable(v)}
FULL = os.environ.get("EXPLAIN") in ("full", "cont")
if FULL:                                                                    # 完全版で足す章の絵
    import explain_full; PIC.update(explain_full.PIC); SPACE |= explain_full.SPACE


# ---- 登場人物（坂本アヒルさんの立ち絵素材。explain_art.py が書き出した絵を使う。git には入れない）
ART = os.environ.get("EXPLAIN_ART", "C:/Users/17764/tools/ahiru_sozai/png/"); CH = 345                     # CH：画面に出す高さ
POSES = {"ず": ("ふつう", "わーい", "びっくり", "はてな"), "め": ("ふつう", "どや", "びっくり", "わーい")}


def art(who, pose, mouth, blink, K={}):
    q = who, pose, mouth, blink
    if q not in K:
        im = Image.open(f"{ART}{who}_{pose}_{mouth}{int(blink)}.png"); w, h = im.size; im = im.crop((0, int(h * .02), w, int(h * (.63 if who == "ず" else .60))))      # 腰から上
        K[q] = im.transpose(Image.FLIP_LEFT_RIGHT) if who == "め" else im                                                                    # めたんは、ずんだもんの方を向かせる
        K[q] = K[q].resize((round(im.width * CH * 2 / im.height), CH * 2), Image.LANCZOS)
    return K[q]


def chara(who, pose, beat, talk, loud, blink, K={}):
    """beat：拍（体のゆれ）、loud：声の大きさ（口の開き）"""
    pose = pose if pose in POSES[who] else "ふつう"; m = 0 if not talk or loud < .03 else 1 if loud < .09 else 2; ph = math.sin(math.pi * beat); q = (who, pose, m, bool(blink), round(ph * 5), talk)
    if q not in K:
        a = art(who, pose, m, blink); ph = q[4] / 5; im = Image.new("RGBA", (1000, 1000)); h = int(a.height * (1 + (.018 if talk else .006) * abs(ph))); b = a.resize((a.width, h), Image.BILINEAR); im.alpha_composite(b, (500 - a.width // 2, 1000 - h)); im = im.rotate((1.2 if talk else .6) * ph, Image.BICUBIC, center=(500, 1000)); im = im.resize((500, 500), Image.LANCZOS)
        if not talk:
            im = Image.merge("RGBA", [c.point(lambda v: int(v * .9)) for c in im.split()[:3]] + [im.getchannel("A")])                      # 聞いている人は、少し暗く
        K[q] = im
    return K[q]


def chunks(x):
    """長い文は、句点で区切って順に出す：[(字幕, 始まりの割合)]"""
    p = [s + "。" for s in x.split("。") if s]; p[-1] = p[-1] if x.endswith("。") else p[-1][:-1]; out = []
    for s in p:
        if out and len(out[-1]) + len(s) <= 58:
            out[-1] += s
        else:
            out.append(s)
    n = 0; r = []
    for s in out:
        r.append((s, n / len(x))); n += len(s)
    return r


def wrap(s, n=33):
    if len(s) <= n:
        return s
    k = len(s) / 2 if len(s) <= 2 * n else n; b = [i + 1 for i, ch in enumerate(s[:-1]) if ch in "、。！？"] or [i + 1 for i, ch in enumerate(s[:-1]) if ch in "はがをにでと "]; b = [i for i in b if i <= n and len(s) - i <= 2 * n] or [n]; i = min(b, key=lambda i: abs(i - k)); return s[:i] + "\n" + wrap(s[i:].strip(), n)


PX, PY, PW, PH = 128, 14, 1024, 469                                           # 絵の場所
WHO = {"ず": ("ずんだもん", (88, 170, 60)), "め": ("四国めたん", (222, 88, 150))}


def back(K={}):
    if not K:
        im = Image.new("RGB", (W, H), (222, 240, 206)); d = ImageDraw.Draw(im)
        for y in range(-20, H + 40, 44):
            for x in range(-20 + 22 * (y // 44 % 2), W + 40, 44):
                d.rectangle([x, y, x + 13, y + 13], fill=(210, 232, 190))
        d.rounded_rectangle([PX - 7, PY - 7, PX + PW + 7, PY + PH + 7], 16, fill=(120, 178, 92)); K[0] = im
    return K[0].copy()


def frame(T, t, loud):
    """時刻 t の画面"""
    j = max(i for i, x in enumerate(T) if x[0] <= t); t0, d, ch, n, pic, x, who, pose = T[j]; s = t - t0; u = clamp(s / (d - .3)) if n is not None else clamp(s / d)
    if n is None:
        c = C(); c.r(0, 170, W * ease(s * 3), 410, GREEN, None, rad=0); c.t(640, 225, f"第 {ch} 章", 34, (235, 255, 225)); c.t(640, 315, x, 74, (255, 255, 255), f=F2)
    else:
        nm, *a = pic; c = C(DARK if nm in SPACE else PAPER); a = tuple(a); PIC[nm](c, a, a[0] + (a[1] - a[0]) * u if len(a) == 2 else u, s)
        if nm in SHIFT:
            m = Image.new("RGB", c.im.size, c.bg); m.paste(c.im, (SHIFT[nm] * SS, 0)); c.im = m
    im = back(); im.paste(c.im.resize((PW, PH), Image.LANCZOS), (PX, PY)); g = ImageDraw.Draw(im)
    if n is not None:
        name, col = WHO[who]; g.rounded_rectangle([222, 520, 1058, 706], 22, fill=(255, 255, 255), outline=col, width=5); k = font(24); w = g.textlength(name, font=k); p = 252 if who == "め" else 1028 - w - 36; g.rounded_rectangle([p, 501, p + w + 36, 539], 14, fill=col); g.text((p + 18 + w / 2, 520), name, font=k, fill=(255, 255, 255), anchor="mm")
        w = [q for q, k in chunks(x) if k <= u + 1e-9][-1]; w = wrap(w, 25); g.multiline_text((640, 624), w, font=font(31 if w.count("\n") < 3 else 27), fill=INK, anchor="mm", align="center", spacing=10)
    for q, cx in (("め", 118), ("ず", 1158)):
        talk = who == q; last = next((T[i][7] for i in range(j, -1, -1) if T[i][6] == q), "ふつう"); p = chara(q, last, t / BEAT + (.5 if q == "め" else 0), talk, loud, (t + (1.7 if q == "め" else 0)) % 4.1 < .16); im.paste(p, (cx - 250, H - 494), p)
        if talk and "？" in x and s < 1.8:
            g.text((cx + (96 if q == "め" else -104), 392), "？", font=font(60), fill=WHO[q][1], anchor="mm", stroke_width=5, stroke_fill=(255, 255, 255))
    return im


def load(o):
    D.update(pickle.load(open(f"{o}/data.pkl", "rb"))); FULL and explain_full.load(o)


def loudness(o, T):
    from explain_sound import SR, wav
    n = int((T[-1][0] + T[-1][1]) * FPS) + 1; r = np.zeros(n)
    for t, d, ch, k, pic, x, who, _ in T:
        try:
            w = wav(f"{o}/v{k:03d}.wav")
        except (OSError, TypeError):
            continue
        for i in range(int(len(w) / SR * FPS)):
            q = w[int(i * SR / FPS):int((i + 1) * SR / FPS)]; j = int(t * FPS) + i
            if j < n:
                r[j] = np.sqrt((q ** 2).mean())
    return r


def part(o, i, a, b):
    load(o); T = timeline(o); L = loudness(o, T); p = f"{o}/part{i:02d}.mp4"
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-r", "24", "-c:v", "libx264", "-crf", "21", "-pix_fmt", "yuv420p", p], stdin=subprocess.PIPE)
    for k in range(a, b):
        ff.stdin.write(frame(T, k / FPS, L[min(k, len(L) - 1)]).tobytes())
    ff.stdin.close(); assert ff.wait() == 0; return p


def main(o, out, only=None):
    T = timeline(o)
    if only:
        load(o); im = []
        for q in only.split(","):
            n, f = (q.split("@") + [".6"])[:2]; t0, d, *_ = next(x for x in T if x[3] == int(n)); im.append(frame(T, t0 + d * float(f), .1 * (int(n) % 3)))
        k = 4; s = Image.new("RGB", (640 * k, 360 * -(-len(im) // k)))
        for i, x in enumerate(im):
            s.paste(x.resize((640, 360), Image.LANCZOS), (640 * (i % k), 360 * (i // k)))
        s.save(out); return
    n = int((T[-1][0] + T[-1][1] + 1) * FPS); K = 24; e = [n * i // K for i in range(K + 1)]
    with ProcessPoolExecutor(6) as ex:
        P = list(ex.map(part, [o] * K, range(K), e[:-1], e[1:]))
    open(f"{o}/list.txt", "w").write("".join(f"file '{p.split('/')[-1]}'\n" for p in P))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", f"{o}/list.txt", "-i", f"{o}/sound.wav", "-c:v", "copy", "-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "192k", "-shortest", "-movflags", "+faststart", out], check=True); print("できた", out, n, "コマ")


if __name__ == "__main__":
    main(*sys.argv[1:4])
