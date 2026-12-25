# リポジトリの地図（どこに何があるか）

このリポジトリのどこに何があるかを、目的別とフォルダ別にまとめた案内です。最終更新：2026年12月23日。

## 目的から探す

| 知りたいこと・やりたいこと | 見る場所 |
|---|---|
| 今どうなっているか、次に何をするか | [docs/STATUS.md](STATUS.md) |
| これまでに何を調べ、何がわかったか（経緯） | [docs/RESEARCH_LOG.md](RESEARCH_LOG.md)（節ごとに日付つき。44 節：周期 80 の銃と ±1、45 節：自動の計算） |
| 3,6/5 のチューリング完全性の証明 | [docs/PROOF_TURING.md](PROOF_TURING.md)（正本）、[docs/PAPER_DRAFT.md](PAPER_DRAFT.md)（日本語の論文の下書き。図は `docs/paper_fig/`、`search/logic36_paper_figs.py` で作り直せる）、[docs/SUMMARY_EN.md](SUMMARY_EN.md)（くわしい英語の要約）、[docs/FORUM_POST.md](FORUM_POST.md)（フォーラムへの投稿の下書き。日本語訳つき。未投稿）、[docs/REVIEW_GUIDE.md](REVIEW_GUIDE.md)（証明を確かめてくれる人への案内） |
| 解説動画の説明文 | [docs/VIDEO_DESCRIPTION.md](VIDEO_DESCRIPTION.md)（題名の案、章の時刻、表記、公開の前に確かめること。GitHub のリリース `video-1plus1` に置いた） |
| 研究の概要（論文の形の説明） | [README.ja.md](../README.ja.md)（日本語）、[README.md](../README.md)（英語） |
| 見つけた形を 3D で動かして見る | `viewer/found/` の各ファイルを実行（1 つずつ）、または `python viewer/view_found.py`（一覧から選ぶ） |
| 見つけた宇宙船 | [search/ships/](../search/ships/)、[search/README.md](../search/README.md) の「見つけた宇宙船」 |
| 見つけたグライダー銃 | [search/runs/](../search/runs/) の `gun_*.rle3`（下の「見つけたもの」） |
| 論理回路の部品（AND・NOR・カウンタなど） | [search/runs/](../search/runs/) の `logic_3-6-5_*` |
| 計算の ON・OFF、動いているかの確認 | タスクバーの通知領域の丸いアイコン（下の「自動の計算」） |
| 探索プログラムの使い方 | [search/README.md](../search/README.md) |
| Claude への作業の決まり | [CLAUDE.md](../CLAUDE.md) |

## フォルダの全体図

```
life-game-3d/
├─ README.ja.md / README.md   研究の概要（日本語・英語）
├─ CHANGELOG.md               変更の履歴
├─ CLAUDE.md                  Claude への作業の決まり
├─ CITATION.cff / LICENSE     引用のしかた・ライセンス
├─ requirements.txt           必要な Python のパッケージ
├─ docs/                      記録と案内
│   ├─ MAP.md                 この地図
│   ├─ STATUS.md              今の状況
│   ├─ RESEARCH_LOG.md        経緯の記録
│   ├─ CLOUD_HANDOFF.md       クラウドのセッションからの引き継ぎ
│   ├─ LOCAL_STATUS.md        ローカルの PC の状況と、クラウドとの分担
│   ├─ cloud_results/         分担したクラウドのセッションの結果（double.md：`double` の丸ごとの計算）
│   ├─ PROOF_TURING.md        3,6/5 のチューリング完全性の証明（人の確認前）
│   ├─ REVIEW_GUIDE.md        証明を確かめてくれる人への案内
│   ├─ paper/                 投稿用の形の論文（LaTeX）。paper_ja.tex と paper_en.tex。補題の証明の全文は appendix_ja.tex と appendix_en.tex。表の数 rows_runs.tex と文献 refs.tex は共通
│   ├─ paper_fig_en/          英語の論文の図（`FIG_LANG=en` を付けて logic36_paper_figs.py）
│   ├─ TEACHER_SUMMARY.md     先生用の 2 ページのまとめ（新規性、発表先の候補、AI の関わり）
│   ├─ PAPER_DRAFT.md         日本語の論文の下書き
│   ├─ SUMMARY_EN.md          英語の要約（未投稿）
│   ├─ VIDEO_DESCRIPTION.md   解説動画の説明文の下書き
│   ├─ DESIGN_COUNTER.md      0 の判定と ±1 をつなぐ設計
│   ├─ paper_fig/             論文の図
│   └─ images/                README の画像
├─ viewer/                    3D で見るための表示プログラム
│   └─ found/                 見つけた形 1 つにつき 1 つの実行ファイル（21 個）
├─ search/                    宇宙船・銃・論理回路の探索プログラム
│   ├─ ships/                 見つけた宇宙船（9 個）
│   ├─ runs/                  小さな結果（銃・部品・一覧）。git に入れる
│   ├─ results/               大きな結果。git に入れない（この PC だけにある）
│   └─ bench/                 速さを比べるための部品の一覧
├─ tests/                     自動テスト（pytest）。`test_paper_numbers.py` は、論文の表と本文の数を記録と比べる
└─ .github/workflows/         GitHub での自動テストの設定
```

## viewer/：3D で見る

| ファイル | 中身 |
|---|---|
| `found/*.py`（21 個） | **見つけた形 1 つにつき 1 ファイル**。形をファイルの中に持っているので、そのまま実行すれば動く（例：`python viewer/found/gun_3-6-5_p80_min48.py`）。名前の始まりで種類が分かる：`ship_`＝宇宙船、`gun_`＝銃、`logic_`＝論理回路 |
| `make_found.py` | `found/` のファイルを作り直す道具（新しい `.rle3` を置いたあとに動かす） |
| `view_found.py` | **見つけた形をすべて一覧から選んで見る**（宇宙船 9・銃 6・3,6/5 の宇宙船・論理ゲート 4・カウンタ 4 の計 24 個）。ファイルのルールで動かすので、ルールの違う宇宙船も正しく動く。新しい `.rle3` を `search/ships/` か `search/runs/` に置けば一覧に加わる |
| `lifegame3d_glider.py` | Bays 4555（B5/S45）のグライダーを見る |
| `lifegame3d_gun.py` | 3,6/5 のグライダー銃を見る |
| `lifegame3d_balanced.py` | 3 次元用に調整したルール（Bays 4555）で、ちょうどよく続く様子を見る |
| `lifegame3d_explode.py` | 2 次元と同じルール（B3/S23）のままだと増えすぎる様子を見る |
| `lifegame2d.py` | ふつうの 2 次元のライフゲーム |
| `view3d.py` | 上のプログラムが使う、計算と表示の共通部分 |

見つけた形（`.rle3`）は、Golly の 3D.lua で開いて動かせます。

## 見つけたもの

| もの | ファイル | 説明 |
|---|---|---|
| 宇宙船 9 個 | [search/ships/](../search/ships/) | 4 つは ConwayLife フォーラムで新しいと認められた（RESEARCH_LOG 参照） |
| 3,6/5 の宇宙船（周期 20） | `search/runs/ship_3-6-5_p20_3c4.rle3` | 銃が出す宇宙船。論理回路の信号に使う |
| 銃 1（周期 48） | `search/runs/gun_3-6-5_p48_min58.rle3` | いちばん小さい形（58 セル）。`_min80_sym` は対称な形 |
| 銃 2（候補） | `search/runs/gun_36_5_p96_c34_1.rle3` | 2 種類目の銃の候補（128 セル） |
| 周期 288 の銃 | `search/runs/gun_3-6-5_p288_core.rle3` | 最初に見つかった銃の候補 |
| 周期 80 の銃（候補） | `search/runs/gun_3-6-5_p80_min48.rle3` | 48 セル。80 世代ごとに左右へ 1 隻ずつ。文献・フォーラムとの照合はまだ |
| 周期 120 の銃（候補） | `search/runs/gun_3-6-5_p120.rle3` | 48 セル。120 世代ごとに左右へ宇宙船を出す。縮小と、文献・フォーラムとの照合はまだ |
| 論理ゲート | `search/runs/logic_3-6-5_AND.rle3` ほか NOR・NOT・OR | 銃と衝突で作った論理回路 |
| カウンタの +1・−1 | `search/runs/logic_3-6-5_counter_plus.rle3`、`_minus.rle3` | 静物の位置で数を表す（平らな静物用）。機械で使っているものは `logic_3-6-5_machine_plus.rle3`、`_minus.rle3`（斜めの静物） |
| ルール 110 の回路 | `search/runs/logic_3-6-5_rule110.json` | 無限に並べるとルール 110 が動く置き方（弱い万能性） |
| 知っている銃の一覧 | `search/runs/known_guns.json` | 同じ銃を新発見と数えないための目印 |

## search/：プログラムの分類

### 探索（GPU）
| ファイル | 中身 |
|---|---|
| `gunsearch_gpu.py` | グライダー銃の GPU 探索（今の自動の計算でも使う） |
| `gsearch_gpu.py`、`gpu3d.py` | 宇宙船の GPU 探索と、その土台 |
| `gungpu.py`、`run_rules.py` | 以前の銃の GPU 探索、複数のルールを順に GPU で探す |
| `collide_gpu.py`、`glidehit_gpu.py` | 物どうしの衝突、宇宙船を静物に当てる総当たり |
| `campaign.py`、`campaign_rules.json` | 止めるまで続く探索（ルールを順に回す） |

### 探索（CPU）・SAT
| ファイル | 中身 |
|---|---|
| `gunsearch3d.py`、`gsearch2.py` | CPU の探索（銃・宇宙船） |
| `satparts.py`、`satcore.py`、`satship.py`、`sat_campaign.py`、`sat_check.py` | SAT（論理式を解く道具）で部品や宇宙船を探す |
| `objlib.py` | 静物・振動子などの部品の一覧を作る |

### 確認・目印・集計
| ファイル | 中身 |
|---|---|
| `gunverify.py`、`gunconfirm.py` | 銃の候補が本当に銃かを確かめる |
| `gunsig.py` | 銃の目印（同じ銃かどうかの見分け） |
| `ship_info.py`、`escapes.py`、`analyze.py`、`bench.py` | 宇宙船の情報、出ていった形の集計、結果の分析、速さの比較 |
| `make_video.py`、`make_video.ps1` | 動画を作る |

### 論理回路（`logic36_*.py`、76 個）
チューリング完全を目指す、3,6/5 の論理回路の部品です。
| まとまり | ファイル |
|---|---|
| 土台 | `logic36.py`（宇宙船で論理回路を作る土台）、`logic36_parts.py`（部品の GPU 探索） |
| 衝突の分類 | `logic36_react.py`、`logic36_react4.py`、`logic36_three.py`、`logic36_residue.py`、`logic36_bounce.py`、`logic36_allres.py`、`logic36_sat.py` |
| ゲート・配線 | `logic36_circuit.py`、`logic36_adder.py`、`logic36_wiring.py` |
| カウンタ（静物の位置で数を表す） | `logic36_counter.py`、`logic36_pm.py`、`logic36_pm_check.py`、`logic36_pmcost.py`、`logic36_lanes.py`、`logic36_twolane.py`、`logic36_threelane.py`、`logic36_multilane.py`、`logic36_echo.py`、`logic36_selfecho.py`、`logic36_pair.py`、`logic36_machine.py`、`logic36_machine_check.py` |
| ルール 110 | `logic36_r110.py`、`logic36_r110_proof.py`（有限の検査による証明）、`logic36_r110_run.py`、`logic36_r110_small.py`、`logic36_r110_trace.py` |
| 銃との組み合わせ | `logic36_gunhit.py`、`logic36_gunshift.py`、`logic36_merge.py`、`logic36_side.py`、`logic36_tandem.py`、`logic36_min80.py`（周期 80 の銃を小さくする） |
| ±1 の部品（今の中心） | `logic36_shiftlib.py`、`logic36_minlines.py`、`logic36_minclass.py`、`logic36_module.py`（宇宙船を直接置いた ±1）、`logic36_module2.py`（本物の銃 2 台での ±1、計算中） |
| 0 の判定と ±1 をつなぐ設計の検査 | `logic36_design.py`（設計は [DESIGN_COUNTER.md](DESIGN_COUNTER.md)） |
| ずらす列を信号線 3 本で開閉する ±1 | `logic36_module3.py`（置き方は `runs/logic_3-6-5_module3.json`、元データは `runs/logic_3-6-5_module_words.json` と `runs/logic_3-6-5_shiftlib.json`、テストは `tests/test_logic36_module3.py`） |
| カウンター機械（今の中心） | `logic36_events.py`（変化のあった場所だけを計算する、近似なしの速い計算）、`logic36_golly_cut.py`・`logic36_golly.lua`・`logic36_golly_compare.py`（機械の一部を切り出し、Golly の 3D.lua と比べる）、`logic36_events_run.py`（それで機械を丸ごと動かす。U22 も動く）、`logic36_events_long.py`（とても長い計算用。使わない記録を捨て、途中の形を保存して再開できる）、`logic36_events_cells.py`（その途中の盤面の全体を、隣のマスを数えるだけの計算で 48 世代進めて比べる）、`logic36_random_runs.py`（無作為に作った命令表の機械を、配線からセルの計算まで通して確かめる。記録は `runs/logic_3-6-5_random_runs.json`）、`fullspeed.py`（Windows が裏の計算を省電力の CPU に寄せるのを、そのプログラムだけ止める）、`logic36_events_board.py`・`logic36_events_check.py`（全部のセルで比べる）、`logic36_u22_code.py`（U22 に入れるプログラムの番号の読み方）、`logic36_u22.py`（クラウド版の U22 の実行。結果は [cloud_results/u22.md](cloud_results/u22.md)）、`logic36_u22_cells.py`（途中の盤面の全体を、別に書いた素朴なセルの計算で進めて比べる）、`logic36_u22_rows.py`（論文の表）、`logic36_u22_logic_long.py`（下の論理の計算の、長い入力用。最近の 16 コマだけを覚える）、`logic36_u22_logic.py`（万能機械 U22 の回路を論理の計算で動かす）、`logic36_zero.py`（±1 と 0 の判定）、`logic36_compile.py`（命令表から配線を作る）、`logic36_logic.py`（配線を論理として動かす）、`logic36_kinds.py`（衝突 731 種類の検査）、`logic36_module_proof.py`（部品の乱れの範囲）、`logic36_layout_proof.py`（配置の間隔の検査）、`logic36_reach.py`（配線の補題）、`logic36_gun_boxes.py`（銃の検査）、`logic36_flight.py`（数が大きい場合）、`logic36_video.py`（1+1 の動画）、`logic36_gates_video.py`（NOT・NOR・OR・AND と足し算の動画）、`logic36_cluster.py`（広い盤面を厳密に速く計算する）、`logic36_delta.py`（48 世代前と違う所だけを計算し直して、さらに速くする。`logic36_whole.py` と同じ使い方）、`logic36_fuzz.py`（配線プログラムと検査の無作為試験。結果は `runs/logic_3-6-5_fuzz.json.gz`）、`logic36_delta_check.py`（それを前の版と全部のセルで比べる）、`logic36_more.py`（カウンター 3 個の「写す」機械と 4 個の掛け算の機械の配置を作り、検査する）、`logic36_addmachine.py`（足し算の機械の小さな配線）、`logic36_compare.py`（丸ごとの盤面を論理の予想と 1 隻ずつ照合）、`logic36_halt.py`（止まった合図の宇宙船を見る）、`logic36_watch_halt.py`（合図が見える時間に、途中の形を写して調べる見張り）、`logic36_bounds.py`（証明に書く数を計算する）、**`logic36_verify.py`（証明の検査を全部まとめてやり直す。入力は `runs/logic36_parts/`）**、`logic36_independent.py`（numpy だけの別の計算で、公開している形を確かめる）、`logic36_start_check.py`（はじめの形を、作る時刻をずらしてマス単位で比べる）、`logic36_cross_check.py`（丸ごとの計算に使う速い計算と、別の AI が書いた計算を、盤面の全部のセルで比べる）、`logic36_kill_time.py`（衝突で宇宙船が消える時刻が、まわりによらないこと。衝突の広げた箱も作る）、`logic36_spec.py`（部品を数とセルだけで書き出す。再実装用）、`independent/`（それだけを見て別の AI が書いた検査）、`explain_script.py`・`explain_data.py`・`explain_sound.py`・`explain_art.py`・`explain_video.py`（はじめての人向けの解説動画の、台本・計算の記録・声と BGM・立ち絵の書き出し・画面）、`explain_full.py`（その完全版で足す 4 章の絵）、`explain_join.py`（公開済みの 15 分の動画に足す章をつなぐ。続きだけの版も）、`logic36_whole.py`（機械を丸ごと動かす）、`logic36_whole_record.py`（その動画のための記録を取る）、`logic36_whole_video.py`（記録を動画にする）。証明の文書は [PROOF_TURING.md](PROOF_TURING.md) |
| 一般の配線の機械（命令を選ぶ回路を全部持つ機械）の全体の動画 | `search/logic36_general_record.py`（全部のセルを計算しながら記録を取る。論理の予想と照合しながら進む）、`logic36_general_video.py`（画面と書き出し。Linux の Noto Sans CJK を使う）。万能機械 U22 の場面だけは、セルの計算ではなく論理の計算から描く |
| 学術風の 1+1 の動画（語り・字幕・曲） | `search/logic36_film.py`（画面と書き出し）、`logic36_film_music.py`（曲）、`logic36_film_voice.py`（語りと音の仕上げ）。動画は git の外（`search/results/video/film_1plus1.mp4`） |

### 自動の計算
| ファイル | 中身 |
|---|---|
| `idlerun.py` | 見張り役。電源につながっていて、ON か 10 分操作がないときだけ計算を動かし、そうでなければ一時停止する |
| `idletray.py` | 通知領域のアイコン。緑＝ON で計算中、橙＝ON で電源待ち、青＝OFF だが空き時間なので計算中、灰＝OFF で待機中。左クリックで ON/OFF |
| `idletune.py` | GPU の使用率・電力と CPU の働きを測り、CPU の働き手の数を自動で調整する |
| `autorun.json` | 段の表。上から順に動かす計算と、GPU の探索の設定 |
| `lowrun.py`、`pausectl.py` | 低い優先度で動かす・一時停止するための小道具 |

## git に入っていないもの（この PC だけにある）

| もの | 場所 |
|---|---|
| 大きな結果 | `search/results/`（自動の計算の要約は `search/results/autorun/summary.txt`、働き手の調整の記録は `tune.log`） |
| 見張り役の自動起動 | Windows のタスクスケジューラ「life3d-idlerun」（ログオンのときに起動） |
| 毎朝 8 時の確認 | Claude のアプリの予定「【毎朝】3D ライフの計算の確認」（Claude のアプリが開いているときだけ動く） |
| ON/OFF のショートカット | デスクトップの「3Dライフ 計算 ONOFF」（Ctrl+Alt+L） |
| 手元だけのメモや下書き | リポジトリの直下（`.git/info/exclude` で git から外してある） |

## ブランチ

- 12月23日の時点では、`main` のほかに `module3`（PR 11）、`counter-machine`（PR 12。いちばん新しい）、`counter-design`（マージ済み）、クラウドの作業用の `claude/sleepy-knuth-th8b5u` があります。作業するときはブランチを切って PR にし、マージしたらブランチを消します。
- 見張り役は、このフォルダのファイルを使って動いています。計算中にブランチを切り替えると、動いているプログラムと食い違うことがあります。
