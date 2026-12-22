"""解説動画の音：VOICEVOX（ずんだもん・四国めたん）の声と歌、BGM。
usage: python -X utf8 explain_sound.py voice DIR     声を作る（VOICEVOX ENGINE を 127.0.0.1:50021 で動かしておく）
       python -X utf8 explain_sound.py mix DIR       声・BGM・効果音を 1 つの sound.wav にまとめる"""
import json
import os
import sys
import urllib.parse
import urllib.request
import wave

import numpy as np

from explain_script import SCRIPT, YOMI

URL = "http://127.0.0.1:50021"; SR = 48000; CARD, GAP = 2.4, .3                # 章の題の長さ、行と行の間（秒）
BPM = 138; BEAT = 60 / BPM; SONG = 32 * BEAT


def yomi(t):
    for a, b in YOMI:
        t = t.replace(a, b)
    return t


def post(path, body=None, **q):
    r = urllib.request.Request(URL + path + "?" + urllib.parse.urlencode(q), data=json.dumps(body).encode() if body is not None else b"", headers={"Content-Type": "application/json"}); return urllib.request.urlopen(r, timeout=300).read()


def voice(o):
    sp = json.loads(urllib.request.urlopen(URL + "/speakers").read()); sid = {k: next(s["id"] for x in sp if x["name"] == nm for s in x["styles"] if s["name"] == "ノーマル") for k, nm in (("ず", "ずんだもん"), ("め", "四国めたん"))}; kana = []; n = 0
    for _, ls in SCRIPT:
        for who, t, *_ in ls:
            if who != "歌":
                q = json.loads(post("/audio_query", text=yomi(t), speaker=sid[who])); q.update(speedScale=1.06, intonationScale=1.2, outputSamplingRate=SR, outputStereo=False, prePhonemeLength=.05, postPhonemeLength=.1); kana.append(f"{n:03d} {who} {t}\n    {q['kana']}")
                open(f"{o}/v{n:03d}.wav", "wb").write(post("/synthesis", q, speaker=sid[who]))
            n += 1
    open(f"{o}/kana.txt", "w", encoding="utf8").write("\n".join(kana)); print("声", n, "行"); sing(o)


def sing(o):
    """2 人の歌：旋律 A をずんだもん、B を 2 人で。歌詞は「ずんだだ なのだよ」だけ（元の歌詞は使わない）"""
    ly = "ず ん だ だ な の だ よ ず ん だ だ の だ だ - ず ん だ だ な の だ よ ら ら ら ら ら ら ら -".split(); fps = 93.75; e = BEAT / 2
    for who, sid in (("ず", 3003), ("め", 3002)):
        ns, end = [dict(key=None, frame_length=round(.2 * fps), lyric="")], .2; t = .2; pos = round(.2 * fps)
        for part in (A, B):
            for k, n in enumerate(part[0].replace("|", " ").split()):
                t += e; f = round(t * fps) - pos; pos += f; i = NOTE[n[0]] + 12 * (int(n[-1]) + 1) if n != "-" else None
                if i is None:
                    ns.append(dict(key=None, frame_length=f, lyric=""))
                else:
                    ns.append(dict(key=i, frame_length=f, lyric=ly[k] if ly[k] != "-" else "ら"))
        ns.append(dict(key=None, frame_length=round(.2 * fps), lyric="")); q = json.loads(post("/sing_frame_audio_query", dict(notes=ns), speaker=6000)); q.update(outputSamplingRate=SR, outputStereo=False); open(f"{o}/sing_{who}.wav", "wb").write(post("/frame_synthesis", q, speaker=sid))
    print("歌")


def wav(p):
    w = wave.open(p); assert w.getframerate() == SR; return np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768


def timeline(o):
    """[(始まる時刻, 長さ, 章, 行, 絵, 字幕, 話す人, 表情)]。行が None なら章の題。声がまだなら、文字数から決めた仮の長さ"""
    t, n, out = 0., 0, []
    for c, (ttl, ls) in enumerate(SCRIPT):
        if c:
            out.append((t, CARD, c, None, None, ttl, None, None)); t += CARD
        for who, x, pic, *pose in ls:
            p = f"{o}/v{n:03d}.wav"; d = SONG + (1.5 if c else 0) if who == "歌" else (len(wav(p)) / SR if os.path.exists(p) else len(x) * .14) + GAP + (1.2 if pic[0] == "answer" else 0); out.append((t, d, c, n, pic, x, who, pose[0] if pose else "ふつう")); t += d; n += 1
    return out


# ---- BGM：フィンランドの民謡「イエヴァン・ポルカ（サヴィタイパレのポルカ）」の旋律を、この動画のために編曲したもの。C は間に入れる自作の旋律
NOTE = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
A = ("E4 A4 A4 B4|C5 A4 A4 C5|B4 G4 G4 B4|C5 A4 A4 -|E4 A4 A4 B4|C5 A4 A4 C5|E5 D5 C5 B4|C5 A4 A4 -", "Am Am G Am Am Am E Am")
B = ("E5 E5 D5 C5|B4 G4 G4 B4|D5 D5 C5 B4|C5 A4 A4 C5|E5 E5 D5 C5|B4 G4 G4 B4|D5 D5 C5 B4|C5 A4 A4 -", "Am G G Am Am G E Am")
C = ("G5 - E5 G5|D5 E5 F5 D5|C5 - E5 C5|B4 - G4 -|A4 C5 F5 A5|G5 E5 C5 E5|D5 F5 D5 B4|C5 - C5 -", "C G Am Em F C G C")
CH = {"Am": "A2 A3 C4 E4", "Dm": "D3 A3 D4 F4", "E": "E2 G#3 B3 D4", "C": "C3 G3 C4 E4", "G": "G2 G3 B3 D4", "Em": "E2 G3 B3 E4", "F": "F2 A3 C4 F4"}


def hz(n):
    return 440 * 2 ** ((NOTE[n[0]] + ("#" in n) + 12 * (int(n[-1]) + 1) - 69) / 12)


def tone(f, d, kind):
    t = np.arange(int(d * SR)) / SR; s = lambda k: np.sin(2 * np.pi * f * k * t)
    if kind == "木琴":
        return (s(1) + .35 * s(3.93) * np.exp(-t * 30)) * np.exp(-t * 9) * np.minimum(1, t * 400)
    if kind == "笛":
        return (np.sin(2 * np.pi * f * t + .25 * np.sin(2 * np.pi * 5.5 * t)) + .12 * s(2)) * np.minimum(1, t * 40) * np.minimum(1, (d - t) * 30) * .7
    if kind == "低音":
        return (s(1) + .4 * s(2) + .15 * s(3)) * np.exp(-t * 5) * np.minimum(1, t * 200)
    return sum(s(k) * s(1.003) ** 0 / k ** 1.4 for k in (1, 2, 3, 4, 5)) * np.minimum(1, t * 60) * np.minimum(1, (d - t) * 40) * .5 * (1 + .12 * np.sin(2 * np.pi * 6 * t))       # アコーディオン


def tune(part, lead, vol, up=0):
    """16 分音符ではなく 8 分音符 4 つで 1 小節（2 拍）"""
    m, c = part; bar = 2 * BEAT; e = BEAT / 2; out = np.zeros(int((8 * bar + 1) * SR), np.float32)

    def add(x, at, g):
        i = int(at * SR); out[i:i + len(x)] += (x * g)[:len(out) - i]
    for i, (b, ch) in enumerate(zip(m.split("|"), c.split())):
        lo, *hi = CH[ch].split(); f5 = hz(lo) * 1.5
        add(tone(hz(lo), .4, "低音"), i * bar, .5); add(tone(f5 if f5 < 160 else f5 / 2, .4, "低音"), i * bar + BEAT, .42)
        for k in (1, 3):
            for h in hi:
                add(tone(hz(h), .11, "アコーディオン"), i * bar + k * e, .13)
            z = np.random.default_rng(k).normal(size=int(.03 * SR)); add(np.diff(z, prepend=0) * np.exp(-np.arange(len(z)) / 300), i * bar + k * e, .035)
        ns = b.split()
        for k, n in enumerate(ns):
            if n != "-" and lead:
                add(tone(hz(n) * 2 ** up, e * (1.9 if k + 1 < 4 and ns[k + 1] == "-" else .95), lead), i * bar + k * e, vol)
    return out


def song(sec):
    """にぎやかな所と、静かな所をくり返す"""
    bar8 = 16 * BEAT; L = int(bar8 * SR); arr = [(A, "アコーディオン", .3), (B, "アコーディオン", .28), (A, "木琴", .34), (B, "木琴", .32), (C, "木琴", .24), (A, None, 0), (A, "笛", .22), (B, "笛", .2), (C, None, 0)]; cache = [tune(*x) for x in arr]; out = np.zeros(int(sec * SR) + 2 * L + SR, np.float32); i = 0
    while i * L < sec * SR:
        x = cache[i % len(arr)]; out[i * L:i * L + len(x)] += x; i += 1
    return out[:int(sec * SR)]


def jingle(ns, step, kind="木琴"):
    x = np.zeros(int((len(ns) * step + 1.2) * SR), np.float32)
    for i, n in enumerate(ns):
        y = tone(hz(n), 1.1 if i == len(ns) - 1 else .5, kind); j = int(i * step * SR); x[j:j + len(y)] += y
    return x


def mix(o):
    T = timeline(o); sec = T[-1][0] + T[-1][1]; N = int(sec * SR) + SR; v, fx, m, low = (np.zeros(N, np.float32) for _ in range(4)); at = 0.; put = lambda a, x, t: (lambda i: a[i:i + len(x)].__iadd__(x[:max(0, len(a) - i)]))(int(t * SR))
    for t, d, c, n, pic, x, who, pose in T:
        if who == "歌":                                                      # 歌の始まりで BGM を頭から始め直し、伴奏と拍をそろえる
            put(m, song(t - at + .02) * 1., at); L = 16 * BEAT; put(m, tune(A, None, 0) + tune(A, "木琴", .16), t); put(m, tune(B, None, 0) + tune(B, "木琴", .16), t + L); low[int(t * SR):int((t + d) * SR)] = 1; at = t + 2 * L
            z, k = wav(f"{o}/sing_ず.wav"), wav(f"{o}/sing_め.wav").copy(); k[:int(L * SR)] = 0; put(v, (z + .8 * k) * .75, t - .2)
        elif n is None:
            put(fx, jingle("E4 A4 C5 E5".split(), .09) * .16, t + .2)
        else:
            w = wav(f"{o}/v{n:03d}.wav"); r = np.sqrt((w[np.abs(w) > .01] ** 2).mean()); put(v, w * .13 / r, t)
            if pic[0] == "answer" and who == "ず" and "答えは" in x:
                put(fx, jingle("A4 A4 A4 C5 E5 C5 E5 A5".split(), .12) * .13, t)
    if sec - at > 3:
        put(m, song(sec - at), at)
    g = .075 + .10 * np.convolve(low[::480], np.ones(20) / 20, "same"); g = np.interp(np.arange(N) / 480, np.arange(len(g)), g); y = v + fx + m * g; y *= np.clip((sec + .6 - np.arange(N) / SR) / 1.2, 0, 1); print("最大", float(np.abs(y).max()), "BGM", float(np.sqrt(((m * g) ** 2).mean()))); y = np.tanh(y * 1.1) * .9
    w = wave.open(f"{o}/sound.wav", "wb"); w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes((y * 32767).astype(np.int16).tobytes()); w.close(); print("長さ", round(sec / 60, 2), "分")


if __name__ == "__main__":
    {"voice": voice, "mix": mix}[sys.argv[1]](sys.argv[2])
