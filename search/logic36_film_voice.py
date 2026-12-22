"""学術風の 1+1 の動画（logic36_film.py）の語りと、音の仕上げ。声は VOICEVOX:青山龍星（低く落ち着いた男性の声。クレジットが要る）。
usage: python -X utf8 logic36_film_voice.py voice DIR（VOICEVOX を動かしておく）／ python -X utf8 logic36_film_voice.py mix DIR 曲.wav 出力.wav"""
import json
import os
import sys
import wave

import numpy as np

from explain_sound import SR as VR, post, wav

SID, SPEED, PITCH = 84, .90, -.02                                           # 青山龍星（しっとり）
# (場面, 場面の中で話し始める時刻（秒）, 字幕（なければ None）, 読み)
SAY = [
 ("title", 2.2, None, "三次元ライフゲームにおける、1たす1の計算。"),
 ("rule", 1.0, None, "三次元の格子に並ぶセルは、生きているか、死んでいるかの、どちらかである。"),
 ("rule", 8.2, None, "生きたセルは、まわりに生きているセルが、さんこか、ろっこあれば、次の世代も生きる。"),
 ("rule", 16.2, None, "死んだセルは、ごこあれば、次の世代に生まれる。規則は、これだけである。"),
 ("gun", 1.0, "これは「銃」。48 世代ごとに、宇宙船を 1 隻ずつ撃ち出す。", "これは、じゅう。四十八世代ごとに、宇宙船を、いっせきずつ撃ち出す。"),
 ("gun", 9.6, "宇宙船の列が、信号を運ぶ。宇宙船があれば 1、なければ 0 と読む。", "宇宙船の列が、信号を運ぶ。宇宙船があれば、いち。なければ、ゼロと読む。"),
 ("all", 1.0, "これが、機械の全体である。1 本の線は、1 列に並んで飛ぶ、多数の宇宙船である。", "これが、機械の全体である。いっぽんの線は、いちれつに並んで飛ぶ、多数の宇宙船である。"),
 ("all", 9.4, "数は、4 セルのブロックの高さで表す。", "数は、よんセルの、ブロックの高さで表す。"),
 ("run1", 1.0, "はじめの数は、A も B も 1。あとは、外から何も加えない。", "はじめの数は、エーもビーも、いち。あとは、外から何も加えない。"),
 ("run1", 9.2, "機械はまず、A が 0 かどうかを調べる。0 ではないので、A から 1 を引く。", "機械はまず、エーがゼロかどうかを調べる。ゼロではないので、エーから、いちを引く。"),
 ("minus", 1.0, "減算。2 隻の宇宙船がブロックに当たり、ブロックは 1 目盛り下がる。", "げんざん。にせきの宇宙船が、ブロックに当たり、ブロックは、ひとめもり下がる。"),
 ("run2", 1.0, "続いて、B に 1 を足す信号が送られる。", "続いて、ビーに、いちを足す信号が送られる。"),
 ("plus", 1.2, "加算。22 隻の宇宙船が、下から順に、ブロックに当たる。", "かさん。にじゅうにせきの宇宙船が、下から順に、ブロックに当たる。"),
 ("plus", 12.0, "ブロックはいったん壊れ、最後に、1 目盛り上で、元と同じ形に戻る。", "ブロックは、いったん壊れ、最後に、ひと目盛りうえで、もとと同じ形に戻る。"),
 ("run3", 1.0, "機械は、最初の手順に戻る。ふたたび、A が 0 かどうかを調べる。", "機械は、最初の手順に戻る。ふたたび、エーがゼロかどうかを調べる。"),
 ("halt", 1.2, "A は 0 である。機械は、停止の合図を出した。B に残った数は、2。", "エーは、ゼロである。機械は、停止の合図を出した。ビーに残った数は、に。"),
 ("result", 1.4, None, "1たす1は、に。およそ、ひゃくななじゅうきゅうまん個のセルが、規則だけに従って、この答えを出した。"),
 ("result", 11.0, None, "途中の宇宙船は、いっせきずつ照合した。予想との食い違いは、なかった。"),
 ("notes", 1.2, None, "同じ部品で、どんな計算もできる。その証明は書き終えたが、人による確認は、まだ受けていない。"),
]


def voice(o):
    os.makedirs(o, exist_ok=True)
    for i, (s, t, c, y) in enumerate(SAY):
        q = json.loads(post("/audio_query", text=y, speaker=SID)); q.update(speedScale=SPEED, pitchScale=PITCH, intonationScale=.95, pauseLengthScale=1.15, outputSamplingRate=VR, outputStereo=False, prePhonemeLength=.05, postPhonemeLength=.15); open(f"{o}/n{i:02d}.wav", "wb").write(post("/synthesis", q, speaker=SID)); print(i, s, t, "長さ", round(len(wav(f"{o}/n{i:02d}.wav")) / VR, 1), q["kana"])


def times(o, shot):
    """[(始まり, 終わり, 字幕)]：動画全体の時刻。前の声が終わって 0.8 秒たつまでは話し始めない。場面の終わりをこえないことも見る"""
    at, L = {n: (a, b) for n, a, b in shot}, []
    for i, (s, t, c, y) in enumerate(SAY):
        a = max(at[s][0] + t, L[-1][1] + .8 if L else 0); b = a + len(wav(f"{o}/n{i:02d}.wav")) / VR; assert b < at[s][1] - .3, (i, s, "声が長すぎる", b, at[s][1]); L.append((a, b, c))
    return L


def mix(o, music, out):
    from scipy.signal import butter, fftconvolve, sosfilt

    from logic36_film import SHOT
    w = wave.open(music); SR = w.getframerate(); m = np.frombuffer(w.readframes(w.getnframes()), np.int16).reshape(-1, 2).T.astype(np.float32) / 32768; N = m.shape[1]; v = np.zeros(N, np.float32); g = np.ones(N // 441 + 1, np.float32)
    for i, (a, b, c) in enumerate(times(o, SHOT)):
        x = wav(f"{o}/n{i:02d}.wav"); x = np.interp(np.arange(int(len(x) * SR / VR)) * VR / SR, np.arange(len(x)), x) if VR != SR else x; r = np.sqrt((x[np.abs(x) > .01] ** 2).mean()); k = int(a * SR); v[k:k + len(x)] += (x * .15 / r)[:N - k]; g[int(a * 100 - 25):int(b * 100 + 25)] = .30
    g = np.convolve(np.pad(g, 40, "edge"), np.hanning(81) / np.hanning(81).sum(), "valid"); g = np.interp(np.arange(N) / 441, np.arange(len(g)), g); rng = np.random.default_rng(1); u = np.arange(int(1.6 * SR)) / SR; ir = sosfilt(butter(1, 2500, fs=SR, output="sos"), rng.normal(size=(2, len(u))) * np.exp(-u * 5.5)); ir /= np.sqrt((ir ** 2).sum(1, keepdims=True))
    v = v + .25 * sosfilt(butter(1, 160, fs=SR, output="sos"), v); y = m * g + v + .10 * np.stack([fftconvolve(v, h)[:N] for h in ir]); p = np.abs(y).max(); y = y / max(1, p / .97); print("最大", float(p), "長さ", N / SR); w = wave.open(out, "wb"); w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes((y.T * 32767).astype(np.int16).tobytes()); w.close()


if __name__ == "__main__":
    {"voice": voice, "mix": mix}[sys.argv[1]](*sys.argv[2:])
