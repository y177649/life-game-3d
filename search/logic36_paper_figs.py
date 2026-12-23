"""論文の下書き（docs/PAPER_DRAFT.md）の図を作る。盤面の図は、どれも本物の世代計算の結果を描く。
usage: python -X utf8 logic36_paper_figs.py DIR [図の番号,…]      （DIR は results/logic36_parts）。出力は ../docs/paper_fig/"""
import json
import os
import re
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import logic36_kinds as K
import logic36_module2 as M2
import logic36_r110 as R
from logic36 import GP, P
from logic36_circuit import SH, V, X, Z
from logic36_compile import module
from logic36_layout_proof import check, settle
from logic36_logic import read_layout

EN = os.environ.get("FIG_LANG") == "en"                                    # 英語の論文の図は FIG_LANG=en で作る
OUT = "../docs/paper_fig_en/" if EN else "../docs/paper_fig/"; SS = 2; FONT = "C:/Windows/Fonts/YuGothB.ttc"
BG, INK, SUB, GRID = (252, 252, 251), (11, 11, 11), (82, 81, 78), (225, 224, 217)
BLUE, ORANGE, AQUA, GRAY = (37, 125, 224), (244, 114, 48), (0, 184, 148), (150, 149, 143)      # AQUA はカウンターの静物
CORN = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], float)
FACE = [((1, 0, 0), (1, 2, 6, 5), .82), ((-1, 0, 0), (0, 3, 7, 4), .82), ((0, 1, 0), (3, 2, 6, 7), .64), ((0, -1, 0), (0, 1, 5, 4), .64), ((0, 0, 1), (4, 5, 6, 7), 1.0), ((0, 0, -1), (0, 1, 2, 3), .5)]
font = lambda s: ImageFont.truetype(FONT, int(s * SS))


TR = [(r"^(\d+) マス$", r"\1 sites"), (r"^(\d+) 世代　(\d+) セル$", r"gen \1: \2 cells"), (r"^(\d+) 世代$", r"gen \1"), (r"^(\d+) 世代：ぶつかる前$", r"gen \1: before"), (r"^(\d+) 世代：ぶつかる途中$", r"gen \1: during"),
      (r"^(\d+) 世代：ぶつかったあと$", r"gen \1: after"), (r"^消す側の宇宙船が「いる」.*", "Killer present: the victim is destroyed"), (r"^消す側の宇宙船が「いない」.*", "Killer absent: the victim passes"), (r"^消す側$", "killer"), (r"^消される側$", "victim"),
      (r"^衝突でくずれたセル$", "debris of the collision"), (r"^はじめ：数 0$", "start: value 0"), (r"^1 隻目が近づく$", "first ship arrives"), (r"^途中$", "in progress"), (r"^終わり：数 1$", "end: value 1"), (r"^第 (\d+) 世代$", r"gen \1"),
      (r"^静物（4 セル）$", "still life"), (r"^宇宙船と、反応の途中のセル$", "ships and reacting cells"), (r"^カウンター (\d)$", r"counter \1"), (r"^軸の長さ = (\d+) マス$", r"axis length = \1 sites"), (r"^論理とカウンターの入り口の列$", "logic lines and counter inputs"),
      (r"^中継の列$", "relays"), (r"^列 (\d+) 本、衝突 (\d+) か所（万能機械 U22、1 コマ (\d+) 枠.*", r"Universal machine U22: \1 lines, \2 collisions, N = \3"), (r"^列 (\d+) 本、衝突 (\d+) か所.*1 コマ (\d+) 枠.*", r"Compact adder: \1 lines, \2 collisions, N = \3"), (r"^([\d,]+) 世代までに (\d) になる$", r"\2 by gen \1"),
      (r"^止まった合図を確認（([\d,]+) 世代）$", r"halt signal observed (gen \1)"), (r"^世代（目盛り 1 つ = 1 コマ = ([\d,]+) 世代）$", r"generation (one tick = one frame = \1 generations)")]


def en(t):
    for a, b in TR:
        if re.match(a, t):
            return re.sub(a, b, t)
    assert t.isascii(), "英語の訳がない：" + t
    return t


class Page:
    def __init__(self, w, h):
        self.w, self.h = w, h; self.im = Image.new("RGB", (w * SS, h * SS), BG); self.d = ImageDraw.Draw(self.im)

    def text(self, x, y, t, s=15, fill=INK, a="lm"):
        t = en(t) if EN else t
        self.d.text((x * SS, y * SS), t, font=font(s), fill=fill, anchor=a, stroke_width=2 * SS, stroke_fill=BG)

    def line(self, p, col, w=1.0):
        self.d.line([(x * SS, y * SS) for x, y in p], fill=col, width=max(1, int(w * SS)))

    def save(self, n):
        os.makedirs(OUT, exist_ok=True); self.im.resize((self.w, self.h), Image.LANCZOS).save(OUT + n); print("書いた", n, flush=True)


def cam(c0, az, el, sc, x0, y0):
    """平行投影：点 → 紙の上の座標。(写す関数, 手前の向き)"""
    ca, sa, ce, se = np.cos(az), np.sin(az), np.cos(el), np.sin(el); right, up, to = np.array([-sa, ca, 0]), np.array([-se * ca, -se * sa, ce]), np.array([ce * ca, ce * sa, se])
    return lambda p: np.stack([(np.asarray(p, float) - c0) @ right * sc + x0, y0 - (np.asarray(p, float) - c0) @ up * sc], -1), to


def cubes(pg, cells, cols, pr, to):
    if not len(cells):
        return
    s = set(map(tuple, cells.tolist())); vis = [f for f in FACE if np.dot(f[0], to) > 0]; pts = pr(cells[:, None] + CORN[None]) * SS
    for i in np.argsort(cells @ to):
        for n, ix, sh in vis:
            if tuple(cells[i] + n) not in s:
                c = tuple(int(v * sh) for v in cols[i]); pg.d.polygon([tuple(pts[i][k]) for k in ix], fill=c, outline=tuple(int(v * .6) for v in c))


def fig1():
    """宇宙船の 20 世代。-y の向きから見て、右が進む向き"""
    pg = Page(1080, 470)
    for j, t in enumerate((0, 4, 8, 12, 16, 20)):
        x0, y0 = 185 + 355 * (j % 3), 130 + 225 * (j // 3); c = SH[X].at(t); c0 = np.array([SH[X].at(0)[:, 0].min() + 14., 3, 3]); pr, to = cam(c0, -np.pi / 2 + .25, .35, 9.6, x0, y0)
        m = int(SH[X].at(0)[:, 0].min())
        for k in (0, 15):
            q = pr([[m + k, -4, -3], [m + k, 10, -3]]); pg.line([tuple(v) for v in q], GRAY, 1.5); pg.text(*(q[0] + [0, 13]), f"{k} マス", 12, SUB, "mm")
        cubes(pg, c, [BLUE] * len(c), pr, to); pg.text(x0 - 160, y0 - 95, f"{t} 世代　{len(c)} セル", 16)
    assert np.array_equal(np.unique(SH[X].at(20), axis=0), np.unique(SH[X].at(0) + [15, 0, 0], axis=0)); pg.save("fig1_ship.png")


def fig2():
    """消す衝突。上の段：消す側がいる、下の段：いない"""
    d = json.load(open(K.OUT)); i = next(i for i, r in enumerate(d["kinds"]) if d["result"][str(i)][0] and r[0] == "B"); A, B = K.base(d["kinds"][i]); pg = Page(1080, 720)
    ship = lambda l, t: SH[l[0]].at(t - l[1]) + l[2]; hit = int(round((A[2] - B[2]) @ V(*B[0]) / .75 + B[1])); ts = (hit - 20, hit - 9, hit + 20); same = lambda a, b: np.array_equal(np.unique(a, axis=0), np.unique(b, axis=0))
    for row, on in enumerate((1, 0)):
        c = np.concatenate([ship(B, ts[0])] + ([ship(A, ts[0])] if on else [])); T = ts[0]
        for j, t in enumerate(ts):
            c = M2.run(c, t - T, 10**6) if t > T else c; T = t; x0, y0 = 190 + 350 * j, 205 + 335 * row; pr, to = cam(A[2] * np.array([1., 0, 0]) + 3, -np.pi / 2 + .5, .4, 4.8, x0, y0 + 45)
            sa, sb = set(map(tuple, ship(A, t).tolist())), set(map(tuple, ship(B, t).tolist())); col = [BLUE if tuple(x) in sa else ORANGE if tuple(x) in sb else GRAY for x in c.tolist()]; cubes(pg, c, col, pr, to)
            pg.text(x0 - 150, y0 - 130, ("0 世代", "11 世代", "40 世代")[j] + ("：ぶつかる前", "：ぶつかる途中", "：ぶつかったあと")[j] * on, 15)
        assert same(c, ship(A, T) if on else ship(B, T)), "衝突の結果が違う"
        pg.text(30, 32 + 335 * row, "消す側の宇宙船が「いる」 → 消される側は消える" if on else "消す側の宇宙船が「いない」 → 消される側はそのまま進む", 18)
    pg.line([(30, 350), (1050, 350)], GRID)
    for x, c, n in ((30, BLUE, "消す側"), (130, ORANGE, "消される側"), (260, GRAY, "衝突でくずれたセル")):
        pg.d.rectangle([x * SS, 692 * SS, (x + 14) * SS, 706 * SS], fill=c); pg.text(x + 21, 699, n, 13, SUB)
    print("種類", i); pg.save("fig2_nor.png")


def fig3(o):
    """カウンターの +1。宇宙船は、ずらす列を通ったあとの線の上に直接置く"""
    L, inp, own, pat = module(o); B = np.array(L.D["block"], np.int64); A, _ = L.ships((1,), 0, 160, 144); on = sorted([(L.ln[l, c], s) for l in (0, 1) for s, c in A[l] if c is not None], key=lambda x: x[0][0] + GP * x[1] - x[0][1][2] / .75)
    arr = [int(np.ceil(q[0] + GP * s - (q[1][2] + 60) / .75)) for q, s in on]; T = min(arr) - 10; end = max(arr) + 300; e = B.copy(); pg = Page(1080, 570); S = {T + 5: "はじめ：数 0", arr[0] + 60: "1 隻目が近づく", arr[len(arr) // 2] + 75: "途中", end: "終わり：数 1"}; j = 0
    while T <= end:
        for a, (q, s) in zip(arr, on):
            if a == T:
                e = np.concatenate([e, SH[Z].at(T - q[0] - GP * s) + q[1]])
        if T in S:
            x0, y0 = 150 + 262 * j, 235; pr, to = cam(np.array([3., 6., 2.]), .5, .25, 7.6, x0, y0); w = e[(e[:, 2] > -34) & (e[:, 2] < 34) & (np.abs(e[:, :2] - 5) < 30).all(1)]; z = 15 * (j == 3); s = set(map(tuple, (B + [0, 0, z]).tolist()))
            for k in (0, 1):
                h = B[0][2] + 15 * k; q = pr([[3, -9, h], [3, 22, h]]); pg.line([tuple(v) for v in q], GRID, 1.5); pg.text(q[0][0] - 8, q[0][1], str(k), 16, SUB, "rm")
            cubes(pg, w, [AQUA if tuple(x) in s and j != 2 else ORANGE for x in w.tolist()], pr, to); pg.text(x0, 34, S[T], 17, INK, "mm"); pg.text(x0, 60, f"第 {T - min(arr) + 5} 世代", 13, SUB, "mm"); j += 1
        if T < end:
            e = M2.run(e, 1, 10**6)
        T += 1
    assert M2.same(e, B + [0, 0, 15]), "+1 の結果が違う"; print("+1 の宇宙船", len(on), "隻")
    for x, c, n in ((30, AQUA, "静物（4 セル）"), (180, ORANGE, "宇宙船と、反応の途中のセル")):
        pg.d.rectangle([x * SS, 540 * SS, (x + 14) * SS, 554 * SS], fill=c); pg.text(x + 21, 547, n, 13, SUB)
    pg.save("fig3_plus1.png")


def salvo(o):
    """機械で使っている +1 と -1 の宇宙船の並びと静物を、1 つの形（RLE3）として書き出す。確かめるのは logic36_independent.py"""
    from ship_info import parse_rle3, rle3
    L, inp, own, pat = module(o); B = np.array(L.D["block"], np.int64)
    for f, n, nm in ((1, 0, "plus"), (-1, 1, "minus")):
        A, _ = L.ships((f,), 0, 160, 144); on = [(L.ln[l, c], s) for l in (0, 1) for s, c in A[l] if c is not None]; T = min(int((-120 - q[1][2]) / -.75 * -1 + q[0] + GP * s) for q, s in on)
        c = np.concatenate([B + [0, 0, 15 * n]] + [SH[Z].at(T - q[0] - GP * s) + q[1] for q, s in on]); assert len(np.unique(c, axis=0)) == len(c); t = rle3(c.tolist(), "3,6/5", int(np.ptp(c, axis=0).max()) + 40)
        open(f"runs/logic_3-6-5_machine_{nm}.rle3", "w", encoding="utf8", newline="\n").write(t); print(nm, len(on), "隻", len(c), "セル", np.ptp(c, axis=0) + 1)


def fig4(o, big=False):
    """小さな機械（big なら万能機械 U22）の配置。銃から、その列の最後の衝突までを線で描く"""
    D = read_layout("runs/logic_3-6-5_u22_layout.json.gz" if big else "runs/logic_3-6-5_addmachine_layout.json.gz"); D = settle(D) if big else D; L = D["L"]; ax = 200000 if big else 3000; bad, st, G = check(o, D); assert not bad; ev = {n: [] for n in L}; pg = Page(1080, 860); seg = []
    for a, ka, b, kb, m in D["kill"]:
        ev[a].append(ka); ev[b].append(kb)
    for n, l in L.items():
        if n in G and n != "START" and ev[n]:
            cl = 0 if n[0] == "r" or n[0] == "g" else 1; k0, k1 = G[n], max(ev[n]); seg.append((cl, np.array(l[2]) + 15 * k0 * V(*l[0]), np.array(l[2]) + 15 * k1 * V(*l[0])))
    pts = np.array([p for s in seg for p in s[1:]]); c0 = (pts.min(0) + pts.max(0)) / 2; pr, to = cam(c0, .65, .5, 1. if big else .031, 462, 370); u = pr(pts)
    if big:                                                                  # 紙に入る大きさに合わせる
        k = min(820 / np.ptp(u[:, 0]), 690 / np.ptp(u[:, 1])); q = pr([c0])[0]; pr, to = cam(c0, .65, .5, k, 470 - k * ((u[:, 0].min() + u[:, 0].max()) / 2 - q[0]), 430 - k * ((u[:, 1].min() + u[:, 1].max()) / 2 - q[1])); u = pr(pts)
    print("紙の範囲", u.min(0), u.max(0), st)
    for cl, a, b in sorted(seg, key=lambda x: x[0]):
        q = pr([a, b]); pg.line([tuple(v) for v in q], (BLUE if cl else (178, 177, 170)), (.9 if big else 1.6) if cl else .4 if big else .9)
    for r, (q, t) in D["base"].items():
        x, y = pr([q])[0]; pg.d.ellipse([(x - 7) * SS, (y - 7) * SS, (x + 7) * SS, (y + 7) * SS], fill=AQUA, outline=INK, width=SS); big or pg.text(x + 12, y, f"カウンター {r}", 16)
    b = np.array([930, 160])
    for d, n in ((V(1, 0, 0), "x"), (V(0, 1, 0), "y"), (V(0, 0, 1), "z")):
        w = pr([c0 + ax * d])[0] - pr([c0])[0]; pg.line([tuple(b), tuple(b + w)], SUB, 1.5); pg.text(*(b + w * 1.18), n, 14, SUB, "mm")
    pg.text(930, 40, f"軸の長さ = {ax} マス", 13, SUB, "mm"); x = 30
    for c, n in ((BLUE, "論理とカウンターの入り口の列"), ((178, 177, 170), "中継の列")):
        pg.line([(x, 830), (x + 24, 830)], c, 3); pg.text(x + 32, 830, n, 14, SUB); x += 280
    pg.text(30, 30, f"列 {st['列']} 本、衝突 {st['衝突']} か所（{'万能機械 U22' if big else '「数を足して止まる」機械'}、1 コマ {D['N']} 枠）", 17); pg.save("fig6_u22.png" if big else "fig4_layout.png")


def fig5():
    """1+1 の数の移りかわり。400 世代ごとに読んだ値"""
    r = json.load(open("runs/logic_3-6-5_addmachine_run_1_1.json")); cn = r["counts"]; end = r["gens"]; pg = Page(1080, 480); x0, x1 = 185, 1040; fx = lambda g: x0 + (x1 - x0) * g / end; F = 57600
    for i in (0, 1):
        yb = 190 + 190 * i; fy = lambda v: yb - 58 * v
        for v in (0, 1, 2):
            pg.line([(x0, fy(v)), (x1, fy(v))], GRID); pg.text(x0 - 14, fy(v), str(v), 14, SUB, "rm")
        pg.text(30, fy(1), f"カウンター {i}", 16); pt = [(fx(0), fy(cn[0][1][i]))]
        for g, v in cn[1:]:
            if fy(v[i]) != pt[-1][1]:
                pt += [(fx(g), pt[-1][1]), (fx(g), fy(v[i]))]; pg.text(fx(g) + 8, fy(v[i]) - 14, f"{g:,} 世代までに {v[i]} になる", 14)
        pg.line(pt + [(x1, pt[-1][1])], BLUE, 2.5)
    h = fx(r["halt"]["gen"]); pg.line([(h, 62), (h, 380)], ORANGE, 2); pg.text(h, 46, f"止まった合図を確認（{r['halt']['gen']:,} 世代）", 14, INK, "mm")
    for g in range(0, end + 1, F):
        pg.line([(fx(g), 380), (fx(g), 386)], SUB); pg.text(fx(g), 400, f"{g:,}", 13, SUB, "mm")
    pg.text((x0 + x1) / 2, 430, "世代（目盛り 1 つ = 1 コマ = 57,600 世代）", 14, SUB, "mm"); pg.save("fig5_counts.png")


if __name__ == "__main__":
    o = sys.argv[1]; R.init(o); w = set(sys.argv[2].split(",")) if len(sys.argv) > 2 else set("123456")
    for n, f in (("1", fig1), ("2", fig2), ("3", lambda: fig3(o)), ("4", lambda: fig4(o)), ("5", fig5), ("6", lambda: fig4(o, True))):
        if n in w:
            f()
