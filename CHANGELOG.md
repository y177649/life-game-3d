# Changelog

このプロジェクトの主な変更点です。書き方は [Keep a Changelog](https://keepachangelog.com/ja/1.1.0/) に、版の付け方は [Semantic Versioning](https://semver.org/lang/ja/) にならいます。

## [Unreleased]

### Added
- 銃の部品の SAT 探索（`search/satparts.py`：eater、reflector、emitter）と、pandas を読み込まない OR-Tools の入り口（`search/satcore.py`）
- グライダー銃の GPU 探索（`search/gungpu.py`, `search/gunsearch_gpu.py`）と CPU での確認（`search/gunverify.py`）

- グライダー銃を 3D の画面で見る `viewer/lifegame3d_gun.py`

### Changed
- 表示プログラムを `viewer/` に、画面の画像を `docs/images/` に移した
- グライダー銃の GPU 探索を「決着した種からすぐ入れ替える」方式に作り直した（32³ の箱で毎秒 6,500 個 → 140万〜270万個）。候補の確認を2段にし、くり返したらすぐ止めるようにした
- `search/satship.py` は、OR-Tools の `cp_model` が読み込めないとき `satcore.py` を使う
- テスト（`tests/`）と GitHub Actions での自動テスト
- `.gitattributes`（改行を LF にそろえる）
- `CLAUDE.md`、`docs/STATUS.md`（今の状況と次にやること）、`docs/RESEARCH_LOG.md`（研究ノート）

## [0.2.0] - 2026-12-11

### Added
- 宇宙船探索のコード（GPU のランダム探索、SAT 探索）と、見つけた宇宙船（`search/ships/`）
- 新しい宇宙船4つ（3D5,7/6 の周期14・2c/7 鏡映型と周期8・c/2、3D2,5/5 の周期4・c/4、3D5,8/5 の周期8・(0,1,1)c/2）。2026年12月10日に ConwayLife フォーラムで報告
- グライダー銃のランダム探索（CPU 版、`search/gunsearch3d.py`）と計画（`search/PLAN_glider_gun.md`）
- README の英語版・日本語版、MIT ライセンス、`CITATION.cff`

## [0.1.0] - 2026-12-10

### Added
- 40×40×40 の3次元ライフゲーム（B3/S23 と Bays 4555）と2次元版、Bays 4555 のグライダー
