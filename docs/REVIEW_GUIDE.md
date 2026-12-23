# 証明を確かめてくれる方への案内

3次元ライフゲームの規則 3,6/5（隣 26 マス、3 か 6 で生存、5 で誕生）がチューリング完全である、という証明の案を確かめるための案内です。

**今の状態**：証明の文章と検査は、AI が書き、別の AI が 11 回読んで直しました。部品の検査と配線の検査は、それぞれ別の AI が一から書き直して同じ結果になりました。**人による確認は、まだ 1 度もありません。** 誤りを見つけてもらうことが目的です。

## 何を主張しているか

どんなカウンター機械と、どんなはじめの数についても、その計算をまねる**有限個**のセルの形を、計算で作れる。くわしい主張は [PROOF_TURING.md](PROOF_TURING.md) の「示すこと」と「『まねる』の意味」にあります。

## 時間に合わせた読み方

| 時間 | 読むもの | わかること |
|---|---|---|
| 15 分 | [PAPER_DRAFT.md](PAPER_DRAFT.md) の要旨、3 節、9 節 | 全体の考え方と限界 |
| 1〜2 時間 | PAPER_DRAFT.md の全体 | どの補題が何を受けもつか |
| 半日〜 | [PROOF_TURING.md](PROOF_TURING.md)（証明の正本） | 証明の細部 |

## とくに見てほしい所

これまでの査読で、すき間や誤りが多く見つかったのは次の所です。

1. **補題 4（カウンター）**：操作の宇宙船がまだ飛んでいる間に判定が来ても、答えが正しいこと。場合分けはもれなくできているか。
2. **補題 7 の段 4（貼り合わせ）**：別々に確かめた部品の動きを、1 つの盤面にまとめてよいこと。
3. **補題 7 の段 5**：有限個のセルから作ったはじめの形が、その盤面の、ある時刻の形と同じであること。
4. **補題 5（配線）**：どんな回路でも、部品をぶつけずに置く場所が必ずあること。
5. **計算機に頼っている所**：プログラムが調べた範囲が、補題に必要な範囲をおおっているか。

## 自分の計算機で確かめる

Python 3.12 で確かめてあります。GPU は要りません。

```powershell
git clone --branch counter-machine https://github.com/y177649/life-game-3d.git
```

```powershell
cd life-game-3d/search
```

```powershell
pip install "numpy<2" scipy numba pytest
```

```powershell
python -X utf8 logic36_verify.py short
```

最後の命令は 4 分ほどで終わり、31 項目が全部「★ 合格」になるはずです。`short` を `long` に変えると、銃・衝突・カウンターを始めから計算し直し、1 + 1 をする機械を丸ごと動かします（約 2 時間）。

作者のプログラムを使わずに確かめたいときは、部品をセルと数だけで書いた `search/runs/logic_3-6-5_spec.json.gz` から始められます。書き直した例が [search/independent/](../search/independent/README.md) にあります。

## プログラムと補題の対応

| 補題 | プログラム（`search/`） |
|---|---|
| 1 世代の計算 | `logic36_machine.py` の `_run`（`logic36_module.py` の `run` から呼ぶ）、`logic36_cluster.py`（別の書き方：`logic36_independent.py`、`independent/ca.py`） |
| 補題 2（銃） | `logic36_gun_boxes.py` |
| 補題 3（衝突） | `logic36_kinds.py`、`logic36_kill_time.py` |
| 補題 4（カウンター） | `logic36_module_proof.py`、`logic36_flight.py` |
| 補題 5（配線） | `logic36_reach.py` |
| 補題 7（配置の検査） | `logic36_layout_proof.py` の `check`、`logic36_logic.py` の `netlist` |
| 文章に書いた数 | `logic36_bounds.py` |
| はじめの形と、丸ごとの計算 | `logic36_whole.py`、`logic36_start_check.py`、`logic36_cross_check.py`、`logic36_halt.py` |

## 見つけたことの伝え方

場所（補題と段、またはファイルと行）、何が問題か、できれば具体的な例を書いてもらえると助かります。「ここが読み取れない」という指摘も役に立ちます。これまでに見つかった誤りと直し方は、[RESEARCH_LOG.md](RESEARCH_LOG.md) の 55・58・60・61・63・66・68・70・72 節にあります。
