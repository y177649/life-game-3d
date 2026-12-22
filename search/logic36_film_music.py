"""学術風の 1+1 の動画（logic36_film.py）の曲。既存の曲や録音は使わず、音も旋律も、このプログラムで作る。
1 小節 4 秒（4 拍）、50 小節。ニ短調で始まり、機械が止まる 38 小節目（148 秒）でニ長調になる。
usage: python -X utf8 logic36_film_music.py 出力.wav"""
import sys
import wave

import numpy as np
from scipy.signal import butter, fftconvolve, sosfilt

SR = 44100; BAR = 4.; NB = 50; NM = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}; rng = np.random.default_rng(36)
#      和音の音（低い方から）。1 つ目は低音
CH = {"D5": "D2 A2 D3 A3", "Dm": "D2 A2 D3 F3 A3 D4", "Bb": "Bb1 F2 D3 F3 Bb3 D4", "Gm": "G1 D2 Bb2 D3 G3 Bb3", "A": "A1 E2 C#3 E3 A3 C#4", "F": "F2 C3 F3 A3 C4 F4", "C": "C2 G2 C3 E3 G3 C4",
      "D": "D2 A2 D3 F#3 A3 D4", "G": "G1 D2 B2 D3 G3 B3", "D/F#": "F#1 D2 A2 D3 F#3 A3", "Bm": "B1 F#2 B2 D3 F#3 B3"}
SEQ = "D5 Dm Bb | Dm Gm Bb C Gm A | Dm Bb F C A | Dm Bb Gm A | Dm F Bb Gm A | Dm Gm A | Bb C | Dm F Gm Bb C A | Dm Gm A | D G D/F# | A Bm G D/F# A | D G A D D".replace("|", "").split()
MEL = {9: "D4 2 A4 2", 10: "Bb4 3 A4 1", 11: "A4 2 C5 1 F4 1", 12: "G4 3 E4 1", 13: "E4 2 C#4 2", 14: "F4 2 D4 1 E4 1", 15: "F4 2 D4 2", 16: "G4 2 Bb4 2", 17: "A4 2 C#5 2", 18: "D5 2 A5 2", 19: "A5 2 G5 1 F5 1", 20: "F5 3 D5 1", 21: "G5 2 D5 2", 22: "E5 3 C#5 1",
       26: "D5 2 F5 2", 27: "E5 2 G5 2", 28: "A4 2 D5 2", 29: "C5 2 F5 2", 30: "D5 2 G5 2", 31: "F5 2 Bb5 2", 32: "E5 2 G5 2", 33: "A5 2 E5 1 C#5 1", 34: "D5 4", 35: "D5 2 G5 2", 36: "A4 1 C#5 1 E5 1 A5 1",
       37: "D5 2 A5 2", 38: "B5 3 A5 1", 39: "A5 2 F#5 1 D5 1", 40: "E5 3 C#5 1", 41: "D5 2 F#5 2", 42: "B5 2 A5 1 G5 1", 43: "A5 2 F#5 2", 44: "A5 2 E5 2", 45: "F#5 2 D5 2", 46: "D5 2 B4 2", 47: "C#5 2 E5 2", 48: "D5 4"}
#      小節ごとの強さ
DYN = [.18, .24, .28, .3, .31, .32, .33, .34, .35, .36, .38, .4, .42, .44, .5, .55, .6, .66, .72, .74, .76, .74, .7, .34, .36, .42, .56, .62, .5, .55, .6, .68, .74, .8, .36, .52, .78, 1., 1., .96, .92, .84, .86, .86, .9, .66, .54, .46, .36, .2]
assert len(SEQ) == NB == len(DYN)


def hz(n):
    return 440 * 2 ** ((NM[n[0]] + n.count("#") - n[1:].count("b") + 12 * (int(n[-1]) + 1) - 69) / 12)


CACHE = {}


def pad(f, kind, bright):
    """大勢で弾く音：倍音のまわりに幅を持たせたスペクトルから、くり返せる 6 秒の音を作る（左右は別の位相）"""
    key = (round(f, 3), kind, round(bright, 1))
    if key not in CACHE:
        N = 1 << 18; fr = np.fft.rfftfreq(N, 1 / SR); s = np.zeros(len(fr))
        for k in range(1, int(9000 / f) + 1):
            c = k * f
            a = {"弦": lambda: k ** -1.05 / (1 + (c / (900 + 3200 * bright)) ** 3), "金管": lambda: k ** -.35 / (1 + (c / (420 + 1500 * bright)) ** 4),
                 "声": lambda: k ** -.9 * (.12 + np.exp(-((c - 620) / 170) ** 2) + .55 * np.exp(-((c - 1050) / 200) ** 2) + .2 * np.exp(-((c - 2700) / 350) ** 2) + (.8 if k == 1 else 0))}[kind]()
            w = {"弦": .011, "金管": .0032, "声": .013}[kind] * c ** .95 + .25; i, j = np.searchsorted(fr, [c - 5 * w, c + 5 * w]); s[i:j] += a / w ** .5 * np.exp(-((fr[i:j] - c) / w) ** 2)
        x = np.stack([np.fft.irfft(s * np.exp(2j * np.pi * rng.random(len(fr))), N) for _ in "LR"]); CACHE[key] = (x / np.sqrt((x ** 2).mean())).astype(np.float32)
    return CACHE[key]


def put(out, x, t, g):
    i = max(0, int(t * SR)); n = min(x.shape[-1], out.shape[1] - i)
    if n > 0:
        out[:, i:i + n] += x[..., :n] * g


def note(out, kind, n, t, d, g, bright, att, rel, pan=0.):
    x = pad(hz(n), kind, bright); L = int((d + rel) * SR); o = rng.integers(x.shape[1]); x = x[:, (o + np.arange(L)) % x.shape[1]]; u = np.arange(L) / SR
    e = np.sin(np.pi / 2 * np.minimum(1, u / att)) ** 2 * np.where(u < d, 1, np.cos(np.pi / 2 * np.clip((u - d) / rel, 0, 1)) ** 2); put(out, x * e * np.array([[1 - pan], [1 + pan]]), t, g)


def harp(out, n, t, g, pan):
    f = hz(n); u = np.arange(int(3.2 * SR)) / SR; x = sum(k ** -1.5 * np.sin(2 * np.pi * f * k * np.sqrt(1 + 2e-4 * k * k) * u) * np.exp(-u * (1.1 + .55 * k) * (f / 260) ** .4) for k in range(1, 9)) * np.minimum(1, u * 350); put(out, x[None] * np.array([[1 - pan], [1 + pan]]), t, g)


def drum(out, n, t, g):
    f = hz(n); u = np.arange(int(3 * SR)) / SR; f = f * (1 + .03 * np.exp(-u * 25)); ph = 2 * np.pi * np.cumsum(f) / SR; x = sum(a * np.sin(r * ph) * np.exp(-u * d) for r, a, d in ((1, 1, 1.6), (1.5, .5, 2.2), (1.98, .32, 3), (2.44, .2, 4)))
    x += sosfilt(butter(2, 900, fs=SR, output="sos"), rng.normal(size=len(u))) * np.exp(-u * 45) * .8; put(out, x[None] * np.array([[1.05], [.95]]), t, g)


def swell(out, t0, t1, g, tail=3.):
    """シンバル：だんだん大きくなり、t1 で頂点"""
    u = np.arange(int((t1 - t0 + tail) * SR)) / SR; d = t1 - t0; x = sosfilt(butter(2, [3500, 14000], "band", fs=SR, output="sos"), rng.normal(size=(2, len(u)))); put(out, x * np.where(u < d, (u / d) ** 3, np.exp(-(u - d) * 1.7)), t0, g)


def main(p):
    out = np.zeros((2, int((NB * BAR + 4) * SR)), np.float32); dry = np.zeros_like(out)
    for b, (c, y) in enumerate(zip(SEQ, DYN)):
        t = b * BAR; ns = CH[c].split(); hold = BAR
        for i, n in enumerate(ns):                                          # 弦の和音（低音は 1 オクターブ下も）
            note(out, "弦", n, t - .15, hold, .036 * y * (1.35 if i == 0 else 1), y, .7, .9, (-.35, .3, -.2, .25, -.1, .15)[i])
        note(out, "弦", ns[0][:-1] + str(int(ns[0][-1]) + 1), t - .15, hold, .03 * y, y * .6, .7, .9)
        if y >= .5:
            for i, n in enumerate(ns[2:]):                                  # 合唱
                note(out, "声", n[:-1] + str(int(n[-1]) + 1), t - .2, hold, .030 * (y - .3), y, .9, 1.1, (-.4, .4, -.15, .2)[i])
        if y >= .7:
            for n in ns[:4]:                                                # 金管の和音
                note(out, "金管", n, t, hold - .1, .040 * (y - .45), y, .28, .6, .1)
        if b in MEL:
            m = MEL[b].split(); u = t
            for n, d in zip(m[::2], map(float, m[1::2])):
                if b < 18:
                    note(out, "金管", n, u, d * .97, .050 * (.35 + y), .35, .16, .5, .15)                    # 前半：ホルン
                else:
                    note(out, "弦", n, u - .06, d, .062 * (.25 + y), min(1, y + .15), .22, .5, -.2); note(out, "弦", n[:-1] + str(int(n[-1]) - 1), u - .06, d, .045 * (.25 + y), y, .22, .5, .2)
                    if y >= .74:
                        note(out, "金管", n[:-1] + str(int(n[-1]) - 1), u, d * .97, .075 * y, y, .1, .4, .1)
                u += d
        if 1 <= b < 49:                                                     # 分散和音（ハープ・ピアノ風）
            up = ns[1:]; pat = [0, 2, 3, 4, 3, 2, 4, 3] if len(up) > 4 else [0, 1, 2, 1, 0, 1, 2, 1]
            for k in range(8 if b >= 9 else 4):
                n = up[pat[k] % len(up)]; harp(dry, n[:-1] + str(int(n[-1]) + 1), t + k * (BAR / (8 if b >= 9 else 4)) + rng.normal() * .006, (.034 if k else .046) * (.55 + .5 * y), (-.3, .3)[k % 2])
        if 28 <= b <= 33 or 18 <= b <= 22:                                  # 刻む低い弦
            for k in range(8):
                note(out, "弦", ns[0][:-1] + str(int(ns[0][-1]) + (k % 4 == 3)), t + k * .5, .22, .055 * y, .55, .03, .16, -.1)
        if b in (0, 9, 14, 18, 20, 23, 26, 28, 30, 32, 37, 38, 39, 40, 41, 42, 43, 44, 45, 48):
            drum(out, ns[0], t, .16 * (.25 + y))
        if b in (37, 39, 41, 44):
            drum(out, ns[1], t + 3, .13 * y); drum(out, ns[1], t + 3.5, .13 * y)
    for a, b, g in ((17, 18, .10), (36, 37, .2)):                           # ティンパニの連打と、シンバル
        for k in range(int((b - a) * BAR * 11)):
            u = k / 11; drum(out, "A2" if g > .15 else "D2", a * BAR + u, g * .45 * (u / ((b - a) * BAR)) ** 1.6 + .004)
    for t0, t1, g in ((52, 56, .02), (68, 72, .035), (108, 112, .02), (141, 148, .085), (176, 180, .03)):
        swell(out, t0, t1, g)
    u = np.arange(int(3.6 * SR)) / SR; ir = rng.normal(size=(2, len(u))) * np.exp(-u * 6.9 / 3.3); lo = sosfilt(butter(1, 2600, fs=SR, output="sos"), ir); ir = (lo * .9 + ir * .18 * np.exp(-u * 4)) * np.minimum(1, u / .025); ir /= np.sqrt((ir ** 2).sum(1, keepdims=True))      # 大きなホールの響き
    x = out + dry; wet = np.stack([fftconvolve(x[i], ir[i])[:x.shape[1]] for i in (0, 1)]); y = x * .75 + wet * .55; y = sosfilt(butter(2, 28, "high", fs=SR, output="sos"), y); T = np.arange(y.shape[1]) / SR
    y *= np.clip(T / 1.5, 0, 1) * np.clip((NB * BAR - T) / 6, 0, 1) ** 1.5; y /= np.percentile(np.abs(y), 99.9) / .8; y = np.tanh(y * 1.05) * .9; y = y[:, :int(NB * BAR * SR)]
    print("1 小節ごとの音の大きさ（dB）", [round(20 * np.log10(np.sqrt((y[:, int(b * BAR * SR):int((b + 1) * BAR * SR)] ** 2).mean()) + 1e-9)) for b in range(NB)], "最大", float(np.abs(y).max()))
    w = wave.open(p, "wb"); w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes((y.T * 32767).astype(np.int16).tobytes()); w.close()


if __name__ == "__main__":
    main(sys.argv[1])
