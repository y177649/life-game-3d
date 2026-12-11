# 今の状況と次にやること

最終更新：2026年12月12日 3時15分（JST）

どのセッション（ローカルの PC でも、クラウドでも）も、作業を始める前にこのファイルを読み、作業を終えたら更新してください。
経緯の詳しい記録は [RESEARCH_LOG.md](RESEARCH_LOG.md) にあります。

## これまでの成果

- **新しい宇宙船4つ**（S1〜S4）。2026年12月10日に ConwayLife フォーラムで報告し、モデレーターから「They all look new to me」と返事をもらった：https://conwaylife.com/forums/viewtopic.php?t=7605
  - S1：3D5,7/6、周期14、2c/7、鏡映型（いちばん価値が高い）
  - S2：3D2,5/5、周期4、c/4
  - S3：3D5,8/5、周期8、(0,1,1)c/2
  - S4：3D5,7/6、周期8、c/2
- **小さめの結果5つ**（C1〜C5）：既知のグライダーにおまけが付いたもの。未報告。
- データ：`search/ships/ships.json` と `search/ships/*.rle3`（Golly 3D.lua で読み込める）
- **グライダーを食べる静物（eater）**：4,5/5 のグライダー用に、8・10・16・34 セルのものを SAT で見つけた（12月12日。端のない空間で動かし直して確認済み。既出かどうかは未確認）。銃を組み立てる部品になる。

## 実行中のもの

| 何 | どこで | 設定 | 開始 | 終わる見込み | 結果の置き場所 |
|---|---|---|---|---|---|
| グライダー銃の GPU 探索 run3（`search/gunsearch_gpu.py`、決着したら入れ替える新方式） | ローカル PC（RTX 4050 Laptop） | 箱 32³、束 2×32768、2 世代ごとに判定、11 ルール×10 分を順番に | 12月12日 1:58 | 12月12日 10:58 | `%TEMP%/gun/run3`（progress.log、summary.json、candidates.jsonl、guns.jsonl、oscillators.jsonl）。終わったら要約を `search/runs/` に入れる |
| SAT：eater（`search/satparts.py eater`） | ローカル PC の CPU（5 スレッド） | 4,5/5 → 5,7/6、触媒の箱 4・5・6、16 世代、横ずれ 0〜±3、各設定 3 解まで | 12月12日 1:53 | 数時間 | `search/results/sat/eater_*.jsonl`（git の外） |
| SAT：reflector（`search/satparts.py reflector`） | ローカル PC の CPU（5＋4 スレッド） | 4,5/5 と 5,7/6、触媒の箱 4・5・6、24 世代、向き (0,-1,-1)・(0,1,-1)・(0,-1,1)、横ずれ 0〜±2 | 12月12日 1:59 | 数時間〜半日 | `search/results/sat/reflector_*.jsonl` |
| 部品の総当たり（chain2）：大きな一覧でグライダーを当てる（4,5/5・5,7/6）→ 同じ振動子どうし（6 ルール、計 2.3 億個） | ローカル PC の GPU（run3 と分け合う） | `glidehit_gpu.py`、`collide_gpu.py --pairs self`、一覧は `search/runs/objlib_2026-12-12.json` | 12月12日 2:52 | 数時間 | `%TEMP%/gun/hit2/<ルール>`、`%TEMP%/gun/col2/<ルール>`（progress.log、summary.json、reactions.jsonl、guns.jsonl） |

- 0:07〜1:05 の旧方式（run1、種を 1024 世代ずつ）は、5,7/6・4,5/5 各約 390 万個、5,6,7/6・2,5/5 の途中まで、候補 0。新方式に替えて止めた。
- 新方式の run2（1:05〜1:58）：5 ルールで計 50 億個（ルールごとの数は RESEARCH_LOG 15 節）。銃は 0。6,7,8/5 と 5,6,7/6 は壁に触れるだけのにせの候補が多く、確認の仕組みを2段にして run3 に替えた。
- 12月12日 2:09 の時点：run3 の 5,7/6 で 13.5 億個（毎秒 225 万個）、候補 2（どちらも銃ではない）。
- 2時〜3時の総当たり（RESEARCH_LOG 17・18 節）：振動子どうし（4,5/5・5,7/6・5,6,7/6、計 1.3 億個）で銃 0。グライダーを触媒に当てる探索（4,5/5・5,7/6、計 400 万発）で、向きが変わる・増える反応は 0。大きな一覧でのやり直し（chain2）が走っている。
- run2 の候補 1,985 個（1,077 の形）は、大きな箱で確かめ直してすべて銃ではなかった（壁に触れるだけのもの）。
- CPU で SAT を回している間、GPU は電力の枠を分け合うので約 30W に下がり、速さは約 12% 落ちる。

## 待っていること

- **PR のマージ（ユーザー）**：#6（銃の GPU 探索の作り直し、SAT の部品探し、satcore）。#3〜#5 は 12月12日までにマージ済み。
- **GitHub の設定（ユーザーの確認待ち）**：マージ済みのブランチ `claude/affectionate-archimedes-eb2ah6`、`claude/glider-gun-search` の削除、main の保護（PR 必須・テスト必須）、マージ後のブランチ自動削除、リポジトリの説明文とトピックの更新、v0.2.0 のリリース。

## 次にやること（候補）

0. **chain2（大きな一覧での総当たり）の結果を見る**。グライダーを出す割合が高いルール（4,5/5・6,7,8/5・6,8/5・5,6,7/6）は、`glidehit_gpu.py --ship search/runs/escapes_survey_2026-12-12.json` でそのルールの宇宙船を当てられる。異なる振動子どうし（`collide_gpu.py --pairs all --minp-pair 11` など）はまだ。
1. **GPU 探索と SAT の結果をまとめる**（ローカル PC）。銃の候補が出たら `gunverify.py` で確かめ、既出かどうかを調べてから報告する。eater は形の重複を除いて `search/runs/` に置く。
2. **reflector が見つかったら銃を組み立てる**：2 つの reflector でグライダーを往復させ、途中で増やす（duplicator）か、振動子でグライダーを作る。必要な部品を SAT（satparts.py）で探す。
3. **振動子を部品として使う**：GPU 探索で、グライダーの列がぶつからない最小の周期（4,5/5 は 11、5,7/6 は 14）以上の振動子がよく出ている（4,5/5 の周期 12・16、5,7/6 の周期 22、5,8/5 の周期 10）。`oscillators.jsonl` の例を調べ、グライダーを当てたときの反応を見る。
4. **CPU での衝突探索**：既知のグライダーどうし、グライダーと小さな静物・振動子を、相対位置と時間差を総当たりでぶつけ、「跳ね返す」「増やす」反応を記録する。
5. SAT の emitter（銃そのもの）は 4×6×6 でも 300 秒で決まらなかった。解くなら、もっと強い SAT ソルバー（kissat など）を使える環境（クラウドの Linux）で。
6. 48×48×64 の大きな箱でも GPU で銃を探す（大きな銃の芯を壁で壊さないため）。

## 環境の制約

### ローカル PC（Windows 11、ノートPC、RTX 4050 Laptop 6GB）

- Windows の「スマート アプリ コントロール」が有効で、署名や評判のない DLL がブロックされる（CuPy、numba-cuda、python-sat、pandas の `_libs/testing`）。**回避しない。**
  - そのため GPU は NVIDIA のドライバ（nvcuda）と NVRTC を ctypes で直接呼んでいる（`search/gpu3d.py`、`search/gungpu.py`）。NVRTC は pip の `nvidia-cuda-nvrtc-cu12` から読み込む。
  - OR-Tools の Python 側の入り口（`cp_model`）は pandas を必ず読み込むので、そのままでは使えない。ソルバー本体は使えるので、`search/satcore.py`（pandas を読み込まない小さな入り口）を通して使う（RESEARCH_LOG 14 節）。
- Python 3.12、numpy 1.26.4（numba のため numpy 2 にしない）。OR-Tools は numpy 2 が入るので、別の仮想環境 `%LOCALAPPDATA%\Packages\Claude_pzs8sxrjxfjjc\LocalCache\Local\lg-sat-venv` に入っている（Claude アプリの中からしか見えない場所。ふつうのターミナルで使うなら別に作る）。
- 電力の上限は 35〜45W。AC アダプタ（付属でない USB-PD のこともある）をつないで回す。バッテリーが減ると GPU の電力上限が 10W まで下がる。
- 電源モードは「最適なパフォーマンス」、AC 電源ではスリープしない設定（12月12日に確認）。ふたを閉じるとスリープすることがあるので、長い計算の間は閉じない。
- CPU（i7-13620H、10 コア 16 スレッド）と GPU は電力の枠を分け合う。CPU を全部使うと GPU は約 30W に下がる。
- タスクマネージャーでは CUDA の計算が 0% に見える。使用率は `nvidia-smi` で見る。

### クラウド（Claude のクラウドセッション）

- Linux、CPU 4コア程度、GPU なし。アプリ制御はないので OR-Tools が使える。
- ConwayLife フォーラムはボット確認（Cloudflare）で読めないことが多い。ローカルのアプリ内ブラウザでも同じ。フォーラムの確認はユーザー側の Chrome から行う（調査担当の Muse に依頼している）。

## 決まりごと

- 「すでに見つかっているものを見つけ直すのがいちばん無駄」。新しいと言う前に、Bays の論文、Bentley の SAT カタログ（Zenodo、DOI 10.5281/zenodo.23839579）、ConwayLife フォーラム、LifeWiki を確かめる。
- フォーラムへの投稿はユーザーが行う（または、ユーザーが確認してから Muse が行う）。
- パターンの共有は RLE3 形式（`search/ship_info.py` の `rle3()`。死セルは `b`、rule は x/y/z と同じ行）。
