# CLAUDE.md

このリポジトリで作業する Claude（ローカルの PC のセッションも、クラウドのセッションも）への案内です。

## 最初に読むもの

1. [docs/STATUS.md](docs/STATUS.md)：今の状況、実行中のもの、次にやること、環境の制約
2. [docs/RESEARCH_LOG.md](docs/RESEARCH_LOG.md)：これまでの疑問・行動・結果の記録
3. [search/README.md](search/README.md)：探索プログラムの説明と使い方
4. [docs/MAP.md](docs/MAP.md)：どこに何があるか（ファイルを足したり動かしたりしたら、ここも直す）

## このリポジトリ

- 3次元ライフゲーム（立方格子、隣26マス、2状態、外総和型）の表示プログラム（`viewer/`）と、宇宙船・グライダー銃の探索プログラム（`search/`）。
- 目標：Carter Bays の3次元ルールで、まだ知られていない宇宙船やグライダー銃を見つけること。
- ルールの書き方：Bays 式の「生存/誕生」（例 `5,7/6` ＝ 5か7で生存、6で誕生 ＝ `B6/S57` ＝ Golly 3D.lua の `3D5,7/6`）。

## 作業の決まり

- **ユーザーへの説明と報告は日本語で書く**（短い途中経過も日本語）。
- **作業のたびに記録を残す**：結果、わかったこと、コードの変更、環境についてわかったことは、`docs/STATUS.md`（今の状況）と `docs/RESEARCH_LOG.md`（経緯）に書いてコミットする。クラウドのセッションは、リポジトリにないことを知る手段がないため。
- 探索の生の結果のうち小さいもの（数百 KB 以下）は `search/runs/` に置く。大きな出力は `search/results/`（git の管理外）に置き、要約だけを `search/runs/` と STATUS に書く。
- 変更はブランチを切って PR にする。main に直接 push しない。コミットメッセージと PR の説明は日本語。
- テスト：`pip install "numpy<2" scipy numba pytest` のあと `pytest -q`。GPU を使うコードはテストしていないので、変えたら手元で GPU と NumPy の結果が一致するかを確かめる。
- 新しい形を「新発見」と言う前に、Bays の論文、Bentley の SAT カタログ、ConwayLife フォーラム、LifeWiki を確かめる（STATUS.md の「決まりごと」）。
- Windows のアプリ制御ポリシーやボット確認（CAPTCHA）は回避しない。
