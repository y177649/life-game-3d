# ConwayLife フォーラムへの投稿の下書き（計算機。12月25日、未投稿）

投稿するかどうか、いつするかはユーザーが決め、ユーザーが投稿する。くわしい英語の要約は [SUMMARY_EN.md](SUMMARY_EN.md)。

**題名**：Counter machines in 3D B5/S36 from finite patterns (claimed Turing complete, please try to break it)

**置き場所**：新しいトピック。12月15日の銃の発表（t=7613）には、このトピックへのリンクだけを返信で書く。

## 本文（BBCode。そのまま貼れる）

```text
Hi everyone,

This is a follow-up to my guns in 3D3,6/5 (B5/S36, 26 neighbours): https://conwaylife.com/forums/viewtopic.php?t=7613 (Andrew, thank you for the kind reply there!)

Using the period-48 gun, I put together working counter machines that start from finitely many cells. I also have a written argument that any counter machine can be built this way, which would make the rule Turing complete. [b]No human expert has checked that argument yet[/b], only AI systems and my own computer checks, so please treat it as a claim. I would be very happy if someone tried to break it.

[b]How it works[/b]
[list]
[*]Signals are streams of the period-20, 3c/4 ship.
[*]In some 90-degree collisions one ship survives untouched and the other vanishes. A gun stream crossed by signals a, b, ... therefore gives NOR(a, b, ...), and the signals go on unchanged.
[*]A counter is a 4-cell still life. Its height divided by 15 is the value. A salvo of 22 ships adds 1, and 2 ships subtract 1. A ship crossing at height 0 tests for zero. (The sliding block idea is Conway's, not mine.)
[*]A small compiler turns an instruction table into a layout.
[/list]

[b]What has been run until it halted[/b]
[list]
[*]1 + 1 = 2 on a compact special-purpose layout: 1,792,009 cells, halt signal seen at generation 240,800
[*]2 x 2 = 4 on a compiled layout: 10,543,973 cells, halt signal seen at generation 8,496,000
[*]A 22-instruction universal counter machine (derived from Korec 1996): 460,819,402 cells, five small starting states, up to about 2.3 billion generations. Every counter operation matched the instruction table. These starting states do not compute anything interesting; they only test that the machine works.
[/list]
In the first run I removed ships that had already passed their last collision. In the universal machine runs nothing was removed; ships in free flight are stored by shape and position.

These machines are far too big for 3D.lua, but here is a smaller gun that you can open there: period 80, 48 cells, one ship each way. (The grid wraps around, so the ships soon come back and hit things.)

[code]
3D version=1 size=64 pos=26,26,26
x=12 y=12 z=12 rule=3D3,6/5
4$5b2o$4b4o$4b4o$5b2o/3$5b2o2$3bo4bo$3bo4bo2$5b2o/3$4bo2bo$3bo4bo$5b2o$5b2o$3bo4bo$4bo2bo8/2o8b2o11$2o8b2o/o10bo$bo8bo9$bo8bo$o10bo!
[/code]

[b]Links[/b]
[list]
[*]Code, layouts and results: https://github.com/y177649/life-game-3d
[*]English write-up with proofs (LaTeX source): https://github.com/y177649/life-game-3d/tree/main/docs/paper
[*]Videos (in Japanese): https://github.com/y177649/life-game-3d/releases/tag/video-1plus1
[/list]

[b]Questions[/b]
[list=1]
[*]Do you know of earlier work on universality from [i]finite[/i] patterns in 3D Life-like rules? The closest I found is Ortunus's gun in B6/S3578 (https://conwaylife.com/forums/viewtopic.php?p=243295), whose description says that register machines were also built in that rule.
[*]Is the period-80 gun above already known?
[*]Can you find a gap in the proof? The routing and control lemmas are where I would look first.
[/list]

The programs, the proof and the draft of this post were written with a lot of help from AI (Claude).
```

## 日本語訳

3D3,6/5 の銃の発表（t=7613）の続きです。周期 48 の銃を使って、有限個のセルから始まるカウンター機械を動かしました。どんなカウンター機械も同じやり方で作れる、という証明の案もあり、正しければこのルールはチューリング完全です。**証明を人の専門家が確かめたことはまだなく**、AI と自分の計算での確認だけなので、「主張」として読んでください。誤りを探してもらえるととてもうれしいです。

- **しくみ**：信号は周期 20・3c/4 の宇宙船の列。直角の衝突の中に、片方が無傷で残り、もう片方が消えるものがあり、これで NOR ができ、信号はそのまま先へ進む。カウンターは 4 セルの静物で、高さ ÷ 15 が値。22 隻で +1、2 隻で −1、高さ 0 を横切る宇宙船で 0 の判定（ブロックを動かす考えは Conway のもの）。命令表から配置を作る小さなコンパイラーがある。
- **止まるまで動かしたもの**：1+1=2（専用の小さな配置、1,792,009 セル、合図は世代 240,800）。2×2=4（コンパイラーの配置、10,543,973 セル、合図は世代 8,496,000）。22 命令の万能カウンター機械（460,819,402 セル、小さな初期状態 5 つ、最長約 23 億世代。増減は全部、命令表と一致。意味のある計算ではなく、動くことの確認）。1+1 では、最後の衝突を終えた宇宙船を取り除いた。万能機械では何も取り除いていない（飛んでいる宇宙船は形と位置で覚える）。
- 機械は大きすぎて 3D.lua では開けないので、開ける小さな銃を載せる：周期 80、48 セル、両側へ 1 隻ずつ（端がつながっているので、宇宙船はすぐ戻ってきてぶつかる）。
- **質問**：(1) 3 次元のライフ型の規則で、**有限個**のセルからの万能性の先行研究を知っているか。いちばん近いのは Ortunus さんの B6/S3578 の銃で、同じルールでレジスター機械も作ったと書いてある。(2) 周期 80 の銃は既知か。(3) 証明にすき間はないか。配線と制御の補題がいちばんあやしい。
- プログラム、証明、この投稿の下書きには AI（Claude）を多く使った。

## 投稿の前に確かめること（ユーザー）

1. ~~t=7613 への返事~~：確認済み（12月25日 21時41分、Muse の報告）。モデレーターの Andrew さんから 12月15日に好意的な返事が 1 件。既出の指摘も反論もない。まだお礼を返していないので、本文の 1 行目に入れ、t=7613 にも下の返信を書く。
2. フォーラムの規則に、AI で書いた文についての決まりがないか（Web 検索では見つからなかった。「ない」と確かめたわけではない）。Ortunus さんの銃の投稿は、AI を使ったことをはじめに書いている。
3. 上の銃を Golly の 3D.lua に貼って、開けて動くか。
4. 投稿の画面で「Disable smilies」にチェックを入れる（「8)」が顔文字に変わるため。前に I6_I6 さんが教えてくれた）。
5. 自分の言葉に直す。質問が来たとき、自分で答えられる内容だけを残す。

## t=7613 への返信（計算機のトピックを立てたあとに）

```text
Thank you, Andrew! The guns turned out to be useful: I used the first one to build counter machines in the same rule. I have started a new topic about it here: (新しいトピックの URL)
```

訳：Andrew さん、ありがとうございます。銃は役に立ちました。1 つ目の銃を使って、同じルールでカウンター機械を作りました。新しいトピックを立てました。

## 書かないこと

「世界初」「証明した」「完成した計算機」。先行研究を全部は確かめておらず、証明は人の確認がまだなので。
