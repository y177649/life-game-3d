# 今の状況と次にやること

最終更新：2026年12月12日 8時30分（JST）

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
- **銃の候補：3D3,6/5（B5/S36）、周期 288**（12月12日、RESEARCH_LOG 20 節）。芯は 212 セル（10×16×39）。288 世代ごとに、3,6/5 で自然に出る周期 20・速さ 3c/4 の宇宙船を +z と −z へ 5 個ずつ出す。端のない空間と大きな箱の両方で確かめた。`search/runs/gun_3-6-5_p288_core.rle3`、宇宙船は `search/runs/ship_3-6-5_p20_3c4.rle3`（36〜252 セル）。**銃も宇宙船も、既出かどうかはフォーラムが読めず未確認**（ユーザーの確認待ち）。

## 実行中のもの

| 何 | どこで | 設定 | 開始 | 終わる見込み | 結果の置き場所 |
|---|---|---|---|---|---|
| **止めるまで続く探索**（`search/campaign.py`、RESEARCH_LOG 23 節） | ローカル PC（GPU と CPU） | 1 周 ≒ 50 分：主な 11 ルールのランダムな種（重みの合計 22 × 120 秒）＋まだ調べていないルール 12 個×15 秒 → 宇宙船の見分け・銃の候補の確認・部品の一覧（CPU）→ 新しい部品で振動子どうし（4,000 万個まで）とグライダー当て（600 万発まで）。`--ship-limit 200 --workers 4` | 12月12日 8:23（PID は `search/results/campaign/pid.txt`） | **ユーザーが止めると言うまで**。止めるには `search/results/campaign/STOP` を作る | `search/results/campaign/`（git の外）：`campaign.log`（「★」が発見）、`discoveries.jsonl`、`found/*.rle3`、`cycles.jsonl`、`ships_catalog.json`、`lib/v<周>.json` |

- 4時15分に前のセッションが止まり、run3・survey2・SAT・chain2 も止まった。その集計は RESEARCH_LOG 19 節（run3 は 73 億個、chain2 はグライダー当て約 9,400 万発・同じ振動子どうし約 2 億個で銃 0）。
- campaign は Claude のセッションから切り離して起動している（セッションが止まっても探索は続く）。止めるときは STOP ファイルを作る（今の段が終わったところで止まる）。急ぐときは pid.txt の番号のプロセスとその子を止める。
- 効率を測るとき（`search/bench.py`）は、campaign の各探索が一時停止のファイルを見て自分で止まるので、そのまま測ってよい。
- CPU で SAT を回すと、GPU は電力の枠（45W）を分け合うので、ランダムな種の速さが 12.7% 落ちる（優先度を下げても同じ。12月12日 8時30分に bench.py で測定）。SAT は成果が少ないので止めている。

## 待っていること

- **3,6/5 の周期 288 の銃の候補が既出かどうか（ユーザー）**：ConwayLife フォーラム（t=7605 ほか 3D のスレッド）で、B5/S36 の銃や 3c/4 の宇宙船が報告されていないかを確かめてほしい（Claude からは Cloudflare の確認画面で読めない。回避しない）。
- **PR のマージ（ユーザー）**：#6（銃の GPU 探索の作り直し、SAT の部品探し、satcore、総当たり、効率の比べ方、campaign）。#3〜#5 は 12月12日までにマージ済み。
- **GitHub の設定（ユーザーの確認待ち）**：マージ済みのブランチ `claude/affectionate-archimedes-eb2ah6`、`claude/glider-gun-search` の削除、main の保護（PR 必須・テスト必須）、マージ後のブランチ自動削除、リポジトリの説明文とトピックの更新、v0.2.0 のリリース。

## 次にやること（候補）

0. **campaign の「★」を見る**：宇宙船は「一覧にない形」というだけで、既出かどうかは別に調べる（決まりごと）。銃の候補は Golly の 3D.lua で目で見て確かめる。
1. **3,6/5 の銃を Golly で確かめ、既出でなければ報告の文を用意する**（投稿はユーザー）。3c/4 の宇宙船（周期 20）も、単独で取り出して形を整理する。
2. **3,6/5 を深く探す**：銃が見つかったルールなので、ほかの銃（もっと小さい・周期の違う）も出るかもしれない。campaign では重み 3。
3. **reflector が見つかったら銃を組み立てる**：2 つの reflector でグライダーを往復させ、途中で増やす。SAT（satparts.py）は reflector の触媒の箱 4 で「解なし」、5・6 は時間切れが多い。
4. SAT の emitter（銃そのもの）は 4×6×6 でも 300 秒で決まらなかった。解くなら、もっと強い SAT ソルバー（kissat など）を使える環境（クラウドの Linux）で。
5. 48×48×64 の大きな箱でも GPU で銃を探す（大きな銃の芯を壁で壊さないため）。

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
