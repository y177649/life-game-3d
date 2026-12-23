"""3,6/5：証明に使う部品の動きを、本物の世代計算から 3D の動画にする（ffmpeg が要る）。
場面 1：銃の列を、直角の列が消す（NOT）。場面 2：カウンター 2 個で 1 + 1（A が 0 でなければ、A を -1、B を +1。A が 0 なら終わり）。
usage: python -X utf8 logic36_video.py DIR 出力.mp4 [静止画だけの番号,…]"""
import json
import os
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import logic36_kinds as K
import logic36_module2 as M2
import logic36_r110 as R
from logic36 import GP, P
from logic36_circuit import SH, V, Z
from logic36_compile import module

W, H, SS = 1280, 720, 2; BG = (13, 17, 28); FONT = "C:/Windows/Fonts/YuGothB.ttc"
COL = {"消す側": (74, 176, 255), "消される側": (255, 150, 60), "銃": (150, 158, 178), "静物": (255, 214, 64), "判定": (74, 176, 255), "±1": (255, 128, 72)}
CORN = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], float)
FACE = [((1, 0, 0), (1, 2, 6, 5), .80), ((-1, 0, 0), (0, 3, 7, 4), .80), ((0, 1, 0), (3, 2, 6, 7), .60), ((0, -1, 0), (0, 1, 5, 4), .60), ((0, 0, 1), (4, 5, 6, 7), 1.0), ((0, 0, -1), (0, 1, 2, 3), .4)]


def font(s):
    return ImageFont.truetype(FONT, s * SS)


def draw(cells, cols, cam, title, sub, legend, guides=(), labels=()):
    """cam = (中心, 水平の角度, 見下ろす角度, 1 マスの大きさ)。平行投影で立方体を奥から描く"""
    c0, az, el, sc = cam; sc *= SS; ca, sa, ce, se = np.cos(az), np.sin(az), np.cos(el), np.sin(el)
    right, up, to = np.array([-sa, ca, 0]), np.array([-se * ca, -se * sa, ce]), np.array([ce * ca, ce * sa, se])
    pr = lambda p: np.stack([(np.asarray(p, float) - c0) @ right * sc + W * SS / 2, H * SS * .54 - (np.asarray(p, float) - c0) @ up * sc], -1)
    im = Image.new("RGB", (W * SS, H * SS), BG); d = ImageDraw.Draw(im)
    for a, b, col in guides:
        q = pr([a, b]); d.line([tuple(q[0]), tuple(q[1])], fill=col, width=SS)
    if len(cells):
        o = np.argsort(cells @ to); s = set(map(tuple, cells.tolist())); vis = [f for f in FACE if np.dot(f[0], to) > 0]; pts = pr(cells[:, None] + CORN[None])
        for i in o:
            x, y, z = cells[i].tolist(); q = pts[i]; col = cols[i]
            for n, ix, sh in vis:
                if (x + n[0], y + n[1], z + n[2]) not in s:
                    d.polygon([tuple(q[k]) for k in ix], fill=tuple(int(v * sh) for v in col), outline=tuple(int(v * sh * .62) for v in col))
    for p, t, col in labels:
        q = pr(p); d.text(tuple(q), t, font=font(20), fill=col, anchor="lm")
    d.text((40 * SS, 30 * SS), title, font=font(32), fill=(240, 244, 255)); d.text((40 * SS, 80 * SS), sub, font=font(20), fill=(176, 188, 214)); x = 40 * SS
    for n in legend:
        d.rectangle([x, (H - 46) * SS, x + 18 * SS, (H - 28) * SS], fill=COL[n]); d.text((x + 28 * SS, (H - 37) * SS), n, font=font(18), fill=(200, 208, 228), anchor="lm"); x += (62 + 19 * len(n)) * SS
    return im.resize((W, H), Image.LANCZOS)


def on_line(c, l, lo=-3, hi=8):
    i = R.ax(l[0]); u = np.delete(c - np.asarray(l[2]), i, 1); return ((u >= lo) & (u <= hi)).all(1)


def scene_not():
    """銃 → 消される列。消す側は 1 1 0 1 0 0 1 1 0 1 …"""
    kinds = json.load(open(K.OUT)); r = next(r for i, r in enumerate(kinds["kinds"]) if kinds["result"].get(str(i), [0])[0] and r[0] == "G" and r[5:7] == r[5:7]); A, B = K.base(r); bits = [1, 1, 0, 1, 0, 0, 1, 1, 0, 1, 0, 1, 1, 0]
    kb = -7; g, s0 = R.place((B[0], B[1] + P * kb, np.asarray(B[2]) + 15 * kb * V(*B[0])), 0); Lk, Lv = A, B; e = g.copy(); S = []; far = 130
    for j, b in enumerate(bits):                                            # 消す側の枠 s0 + 1 + j
        s = s0 + 1 + j; t = Lk[1] + GP * s - round(far / .75)
        if b:
            S.append((int(t), s))
    S.sort(); T = min(0, S[0][0]); e = M2.run(e, 0, 200000) if False else e; T = 0; first = [x for x in S if x[0] <= 0]
    for t, s in first:
        e = np.concatenate([e, SH[Lk[0]].at(0 - Lk[1] - GP * s) + Lk[2]])
    S = [x for x in S if x[0] > 0]; end = int(Lv[1] + GP * (s0 + len(bits)) + 130); c0 = np.asarray(Lk[2], float) + np.array([0, 0, 0]); ax = R.ax(Lv[0])
    while T < end:
        for t, s in S:
            if t == T:
                e = np.concatenate([e, SH[Lk[0]].at(T - Lk[1] - GP * s) + Lk[2]])
        if T % 2 == 0:
            c = e[(np.abs(e - np.asarray(Lk[2])) < 135).all(1)]; k = on_line(c, Lk); v = on_line(c, Lv) & (c[:, ax] * Lv[0][ax] > (np.asarray(Lv[2])[ax] + 15 * kb * Lv[0][ax] + 24 * Lv[0][ax]) * Lv[0][ax])
            col = [COL["消す側"] if a else COL["消される側"] if b else COL["銃"] for a, b in zip(k & ~v | (k & (np.abs(c[:, R.ax(Lk[0])] - Lk[2][R.ax(Lk[0])]) > 14)), v)]
            u = T / end; cam = (np.asarray(Lk[2], float) + 10 * V(*Lv[0]), .55 + .5 * u, .42, 4.6)
            yield c, col, cam, "信号を消す（NOT）", f"青い宇宙船が来た番は、オレンジの宇宙船が消える。来ない番は通り抜ける（下から銃が撃つ）　　第 {T} 世代", ["消す側", "消される側"], (), ()
        e = M2.run(e, 1, 200000); T += 1


def still(c):
    """静物（4 マスだけの塊で、次の世代も同じもの）のマスか"""
    m = np.zeros(len(c), bool)
    if len(c):
        near = (np.abs(c[:, None] - c[None]) <= 3).all(2) if len(c) < 3000 else None
        for i in np.flatnonzero(near.sum(1) == 4):
            q = np.flatnonzero(near[i])
            if (near[q].sum(1) == 4).all() and M2.same(M2.run(c[q], 1, 200000), c[q]):
                m[q] = True
    return m


def scene_add(o):
    """1 + 1。A と B は y の向きに 64 マス離して、同じ盤面に置く"""
    L, inp, own, pat = module(o); B = np.array(L.D["block"], np.int64); td, tt, tq = inp["T"]; off = {"A": V(0, -32, 0), "B": V(0, 32, 0)}; cnt = {"A": 1, "B": 1}; T, az = 0, .38; e = np.concatenate([B + off[k] + [0, 0, 15 * cnt[k]] for k in off])
    fin = lambda: np.concatenate([B + off[k] + [0, 0, 15 * cnt[k]] for k in off]); order = lambda c: np.unique(c, axis=0)

    def show(title, sub, kind):
        now = set(map(tuple, fin().tolist())); c = e[(np.abs(e[:, 0]) < 70) & (np.abs(e[:, 1] - 5) < 75) & (e[:, 2] > -42) & (e[:, 2] < 58)]; m = still(c) if kind == "±1" else np.array([tuple(x) in now for x in c.tolist()], bool); col = [COL["静物"] if a else COL[kind] for a in m]; g, lab = [], []; right = np.array([-np.sin(az), np.cos(az), 0])
        for k in off:
            p = off[k] + [3, 4, 0]; g.append((p + [0, 0, -40], p + [0, 0, 50], (58, 70, 104))); lab.append((p + [0, 0, 54] - right * 1.2, k, (240, 244, 255)))
            for v in range(4):
                g.append((p + [0, 0, 15 * v + 1] - right * 4, p + [0, 0, 15 * v + 1] + right * 4, (110, 122, 156))); lab.append((p + [0, 0, 15 * v + 1.5] + right * 7, str(v), (255, 214, 64) if v == cnt[k] and kind != "±1" else (130, 142, 176)))
        return c, col, (np.array([3., 5., 14.]), az, .13, 6.0), title, sub + f"　　第 {T} 世代", ["静物", "判定", "±1"], g, lab

    def hold(n, title, sub):
        nonlocal az
        for _ in range(n):
            az += .0002; yield show(title, sub, "判定")

    def test():
        nonlocal e, T, az
        t0 = T; z = cnt["A"] == 0
        while T < t0 + 48 * 3 + 370:
            if (T - t0) % 48 == 0 and T - t0 < 48 * 4:
                e = np.concatenate([e, SH[td].at(tt % P - 160) + tq + off["A"]])
            if (T - t0) % 3 == 0:
                az += .0002; yield show("A は 0 か？", "宇宙船が食べられて消えた → A は 0。計算は終わり" if z and T - t0 > 330 else "宇宙船が通り抜けた → A は 0 ではない" if T - t0 > 330 else "0 の高さに、横から宇宙船を当てて調べる", "判定")
            e = M2.run(e, 1, 200000); T += 1
        e = e[np.abs(e[:, 0]) < 60]; assert M2.same(e, fin()), "判定のあとの形が違う"

    def move():
        nonlocal e, T, az
        ins = []
        for k, f in (("A", -1), ("B", 1)):
            A, _ = L.ships((f,), 0, 160, 144); on = [(L.ln[l, c], s) for l in (0, 1) for s, c in A[l] if c is not None]; arr = [int(np.ceil(q[0] + GP * s - (q[1][2] + 110) / .75)) for q, s in on]; m = min(arr)
            ins += [(a - m, SH[Z].at(a - q[0] - GP * s) + q[1] + off[k]) for a, (q, s) in zip(arr, on)]
        t0 = T; end = max(a for a, _ in ins) + 300
        while T < t0 + end:
            for a, c in ins:
                if a == T - t0:
                    e = np.concatenate([e, c])
            if (T - t0) % (5 if T - t0 < 500 else 9) == 0:
                az += .0002; yield show("A を −1 して、B を ＋1 する", "下から来る宇宙船が静物に当たり、A を 1 目盛り下げ、B を 1 目盛り上げる", "±1")
            e = M2.run(e, 1, 200000); T += 1
        cnt["A"] -= 1; cnt["B"] += 1; assert M2.same(e, fin()), "±1 のあとの形が違う"
    yield from hold(75, "1 + 1 を計算する", "黄色い静物の高さが数を表す。いまは A = 1、B = 1"); yield from test(); yield from move(); yield from test(); yield from hold(120, "答え：1 + 1 = 2", "A が 0 になったので終わり。B の高さが答え")


def card(a, b):
    im = Image.new("RGB", (W * SS, H * SS), BG); d = ImageDraw.Draw(im); d.text((W * SS / 2, H * SS * .43), a, font=font(40), fill=(240, 244, 255), anchor="mm")
    for i, x in enumerate(b.split("\n")):
        d.text((W * SS / 2, H * SS * .54 + i * 36 * SS), x, font=font(21), fill=(176, 188, 214), anchor="mm")
    return im.resize((W, H), Image.LANCZOS)


if __name__ == "__main__":
    o, out = sys.argv[1:3]; R.init(o); only = [int(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else None
    if not only:
        ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", "30", "-i", "-", "-c:v", "libx264", "-crf", "19", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
        put = lambda im, k=1: [ff.stdin.write(im.tobytes()) for _ in range(k)]
        put(card("3次元ライフゲーム 3,6/5 の計算部品", "どちらの場面も、本物の規則で 1 世代ずつ計算しています"), 75)
    i = 0
    for sc in (scene_not(), scene_add(o)):
        for fr in sc:
            if only is None:
                put(draw(*fr))
            elif i in only:
                draw(*fr).save(out.replace(".mp4", f"_{i}.png"))
            i += 1
        print("コマ", i, flush=True)
    if not only:
        put(card("この部品を組み合わせてコンピューターを作る", "この動画では、宇宙船を画面の外から直接入れ、次に何をするかはプログラムが選んでいます\nその判断まで宇宙船だけで行う回路は設計済みで、正しく動くことの証明は検査の途中です"), 120); ff.stdin.close(); ff.wait()
