"""学術風の 1+1 の動画（logic36_film.py）の語りと、音の仕上げ。声は VOICEVOX:青山龍星（落ち着いた男性の声。クレジットが要る）。
usage: python -X utf8 logic36_film_voice.py voice DIR（VOICEVOX を動かしておく）／ python -X utf8 logic36_film_voice.py mix DIR 曲.wav 出力.wav"""
import json
import os
import sys
import wave

import numpy as np

from explain_sound import SR as VR, post, wav

SID, SPEED = 13, 1.06                                                      # 青山龍星（ノーマル）
# (場面, 場面の中で話し始める時刻（秒）, 字幕（なければ None）, 読み)
SAY = [
 ("title", 1.0, None, "三次元ライフゲームで、1たす1を計算します。"),
 ("rule", .8, None, "空間を格子に分けて、それぞれのセルを、1か0で表します。"),
 ("rule", 6.6, None, "1のセルは、まわりの26個のうち、1が3個か6個なら、1のままです。"),
 ("rule", 13.4, None, "0のセルは、1が5個なら、1に変わります。規則はこれだけです。"),
 ("gun", .8, "これは「銃」と呼ばれる形です。48 世代ごとに、宇宙船を 1 隻出します。", "これは、銃と呼ばれる形です。48世代ごとに、宇宙船を1隻出します。"),
 ("gun", 8.4, "宇宙船の列で信号を表します。宇宙船がある所が 1、ない所が 0 です。", "宇宙船の列で、信号を表します。宇宙船がある所が1、ない所が0です。"),
 ("all", .8, "機械の全体です。1 本の線は、1 列に並んで飛ぶ宇宙船です。", "機械の全体です。1本の線は、1列に並んで飛ぶ宇宙船です。"),
 ("all", 8.0, "数は、4 セルのブロックの高さで表します。", "数は、4セルのブロックの高さで表します。"),
 ("run1", .8, "はじめは、A も B も 1 です。", "はじめは、AもBも1です。"),
 ("run1", 5.0, "まず、A が 0 かどうかを調べます。0 ではないので、A から 1 を引きます。", "まず、Aがゼロかどうかを調べます。ゼロではないので、Aから1を引きます。"),
 ("minus", .8, "引き算です。宇宙船 2 隻で、ブロックが 1 目盛り下がります。", "引き算です。宇宙船2隻で、ブロックが1目盛り下がります。"),
 ("run2", .8, "次に、B に 1 を足します。", "次に、Bに1を足します。"),
 ("plus", .8, "足し算です。宇宙船 22 隻が、順にブロックに当たります。", "足し算です。宇宙船22隻が、順にブロックに当たります。"),
 ("plus", 13.0, "途中で形が変わり、最後は 1 目盛り上で、元の形に戻ります。", "途中で形が変わり、最後は1目盛り上で、元の形に戻ります。"),
 ("run3", .8, "はじめの手順に戻り、もう一度 A を調べます。", "はじめの手順に戻り、もう一度Aを調べます。"),
 ("halt", .8, "A は 0 なので、計算は終わりです。B の値は 2 です。", "Aはゼロなので、計算は終わりです。Bの値は2です。"),
 ("result", .8, None, "1たす1は、2。約179万個のセルが、規則どおりに動いて求めました。"),
 ("result", 8.8, None, "途中の宇宙船も、予想と1隻ずつ比べて、すべて一致しました。"),
 ("notes", .8, None, "同じ部品で、どんな計算もできると考えています。証明は、いま確認を進めています。"),
]
# 読みと抑揚（VOICEVOX の書き方。' が下がる所、_ が無声、/ が区切り）。文字から決めさせると、助詞が切れて 1 語ごとに上げ下げし、同じ所をくり返すように聞こえた
KANA = """サンジゲンライフゲ'エムデ、イチタスイチ'オ/ケエサンシマ'_ス
クウカンオ'/コオシニ'/ワ'ケテ、ソレ'ゾレノ/セ'ルオ、イチ'カ/ゼ'ロデ/アラワシマ'_ス
イチ'ノ/セ'ルワ、マワリノ'/ニジュウロ'ッコノ/ウチ'、イチ'ガ/サ'ンコカ/ロ'ッコナラ、イチ'ノ/ママ'デ_ス
ゼ'ロノ/セ'ルワ、イチ'ガ/ゴ'コナラ、イチ'ニ/カワリマ'_ス、キ'ソクワ/コレダケデ'_ス
コレワ'、ジュ'ウト/ヨバレル'/カタチデ'_ス、ヨンジュウハ_チセダイゴ'トニ、ウチュウセンオ'/イッ'セキ/ダシマ'_ス
ウチュウセンノ'/レ'ツデ、シンゴオオ'/アラワシマ'_ス、ウチュウセンガ'/ア'ル/トコロガ'/イチ'、ナ'イ/トコロガ'/ゼ'ロデ_ス
キカ'イノ/ゼンタイデ'_ス、イッ'ポンノ/セ'ンワ、イチ'レツニ/ナランデ'/トブ'/ウチュウセンデ'_ス
カ'ズワ、ヨンセ'ルノ/ブロ'ックノ/タ'カサデ/アラワシマ'_ス
ハジメワ'、エ'エモ/ビ'イモ/イチ'デ_ス
マ'ズ、エ'エガ/ゼ'ロカ/ド'オカオ/シラベマ'_ス、ゼ'ロデワ/ナ'イノデ、エ'エカラ/イチ'オ/ヒキマ'_ス
ヒキ'ザンデ_ス、ウチュウセン'/ニ'セキデ、ブロ'ックガ/ヒトメ'モリ/サガリマ'_ス
ツギ'ニ、ビ'イニ/イチ'オ/タシマ'_ス
タシ'ザンデ_ス、ウチュウセン'/ニジュウニ'セキガ、ジュンニ'/ブロ'ックニ/アタリマ'_ス
トチュウデ'/カタチガ'/カワリ'、サ'イゴワ/ヒトメ'モリ/ウエ'デ、モト'ノ/カタチニ'/モドリマ'_ス
ハジメノ'/テ'ジュンニ/モドリ'、モオイチド'/エ'エオ/シラベマ'_ス
エ'エワ/ゼ'ロナノデ、ケエサンワ'/オワリデ'_ス、ビ'イノ/アタイワ'/ニ'デ_ス
イチタスイチ'ワ、ニ'、ヤ'_ク/ヒャクナナジュウキュウマ'ンコノ/セ'ルガ、キソクド'オリニ/ウゴ'イテ/モトメマ'_シタ
トチュウノ'/ウチュウセンモ'、ヨソオト'/イッセキズ'ツ/クラベテ'、ス'ベテ/イッ_チシマ'_シタ
オナジ'/ブヒンデ'、ド'ンナ/ケエサンモ'/デキ'ルト/カンガ'エテ/イマ'_ス、ショオメエワ'、イ'マ/カクニンオ'/ススメテイマ'_ス""".split("\n")
assert len(KANA) == len(SAY)

def voice(o):
    os.makedirs(o, exist_ok=True)
    for i, (s, t, c, y) in enumerate(SAY):
        q = json.loads(post("/audio_query", text=y, speaker=SID)); q.update(accent_phrases=json.loads(post("/accent_phrases", text=KANA[i], speaker=SID, is_kana="true")), speedScale=SPEED, intonationScale=1.08, pauseLengthScale=.9, outputSamplingRate=VR, outputStereo=False, prePhonemeLength=.05, postPhonemeLength=.15); open(f"{o}/n{i:02d}.wav", "wb").write(post("/synthesis", q, speaker=SID)); print(i, s, t, "長さ", round(len(wav(f"{o}/n{i:02d}.wav")) / VR, 1), KANA[i])


def times(o, shot):
    """[(始まり, 終わり, 字幕)]：動画全体の時刻。前の声が終わって 0.6 秒たつまでは話し始めない。場面の終わりをこえないことも見る"""
    at, L = {n: (a, b) for n, a, b in shot}, []
    for i, (s, t, c, y) in enumerate(SAY):
        a = max(at[s][0] + t, L[-1][1] + .6 if L else 0); b = a + len(wav(f"{o}/n{i:02d}.wav")) / VR; assert b < at[s][1] - .3, (i, s, "声が長すぎる", b, at[s][1]); L.append((a, b, c))
    return L


def mix(o, music, out):
    from scipy.signal import butter, fftconvolve, resample_poly, sosfilt

    from logic36_film import SHOT
    w = wave.open(music); SR = w.getframerate(); m = np.frombuffer(w.readframes(w.getnframes()), np.int16).reshape(-1, 2).T.astype(np.float32) / 32768; N = m.shape[1]; v = np.zeros(N, np.float32); g = np.ones(N // 441 + 1, np.float32)
    for i, (a, b, c) in enumerate(times(o, SHOT)):
        x = wav(f"{o}/n{i:02d}.wav"); x = resample_poly(x, SR // 300, VR // 300) if VR != SR else x; r = np.sqrt((x[np.abs(x) > .01] ** 2).mean()); k = int(a * SR); v[k:k + len(x)] += (x * .15 / r)[:N - k]; g[int(a * 100 - 25):int(b * 100 + 25)] = .30
    g = np.convolve(np.pad(g, 40, "edge"), np.hanning(81) / np.hanning(81).sum(), "valid"); g = np.interp(np.arange(N) / 441, np.arange(len(g)), g); rng = np.random.default_rng(1); u = np.arange(int(1.6 * SR)) / SR; ir = sosfilt(butter(1, 2500, fs=SR, output="sos"), rng.normal(size=(2, len(u))) * np.exp(-u * 5.5)); ir /= np.sqrt((ir ** 2).sum(1, keepdims=True))
    v = v + .25 * sosfilt(butter(1, 160, fs=SR, output="sos"), v); y = m * g + v + .10 * np.stack([fftconvolve(v, h)[:N] for h in ir]); p = np.abs(y).max(); y = y / max(1, p / .97); print("最大", float(p), "長さ", N / SR); w = wave.open(out, "wb"); w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes((y.T * 32767).astype(np.int16).tobytes()); w.close()


if __name__ == "__main__":
    {"voice": voice, "mix": mix}[sys.argv[1]](*sys.argv[2:])
