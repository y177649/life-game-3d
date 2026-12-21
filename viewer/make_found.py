"""見つけた形を 1 つずつ、それだけで実行できる Python ファイル（viewer/found/*.py）にする。

search/ships/ と search/runs/ の .rle3 を読み、形の文字列をファイルの中に書き込む。
新しい形を見つけたら、.rle3 を置いてからこれを動かし直す。

  python viewer/make_found.py
"""
import os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import view_found as V

NOTES = {
    "ship_3-6-5_p20_3c4": "3,6/5 の銃が出す宇宙船。周期 20 で 15 マス進む（3c/4）。論理回路の信号に使う",
    "gun_3-6-5_p48_min58": "銃 1 のいちばん小さい形（58 セル）。48 世代ごとに周期 20 の宇宙船を 1 隻出す",
    "gun_3-6-5_p48_min80_sym": "銃 1 の対称な形（80 セル）",
    "gun_3-6-5_p288_core": "銃 1 の最初に見つかった形（212 セル。最初は周期 288 と測った）",
    "gun_36_5_p96_c34_1": "2 種類目の銃の候補（128 セル）",
    "gun_3-6-5_p80_min48": "周期 80 の銃の候補（48 セル）。80 世代ごとに左右へ 1 隻ずつ宇宙船を出す",
    "logic_3-6-5_AND": "論理ゲート AND（銃と「片方だけ無傷で残る衝突」で作った回路）",
    "logic_3-6-5_NOR": "論理ゲート NOR（銃と「片方だけ無傷で残る衝突」で作った回路）",
    "logic_3-6-5_NOT": "論理ゲート NOT（銃と「片方だけ無傷で残る衝突」で作った回路）",
    "logic_3-6-5_OR": "論理ゲート OR（銃と「片方だけ無傷で残る衝突」で作った回路）",
    "logic_3-6-5_counter_plus": "カウンタの +1：宇宙船を当てて静物を 15 マス動かす（数を 1 増やす）",
    "logic_3-6-5_counter_minus": "カウンタの −1：宇宙船を当てて静物を反対へ 15 マス動かす（数を 1 減らす）",
}

TEMPLATE = '''"""{kind}：{name}（ルール 3D{rule}）

{note}

このファイルだけで形を持っているので、そのまま実行すれば動く（動かす部分は viewer/view_found.py）。
  python viewer/found/{file}
元のファイル：{src}
操作：Space 停止・再開、→ 1 世代（停止中）、R 最初から、+/- 速さ、ドラッグか矢印で回す、ホイールで拡大、F 宇宙船を追う、Esc 終わる。
（viewer/make_found.py が作ったファイル）
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import view_found

NAME = {name!r}
KIND = {kindkey!r}
NOTE = {note!r}
PATTERN = """\\
{text}"""

if __name__ == "__main__":
    view_found.play(NAME, KIND, NOTE, PATTERN)
'''


def main():
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "found"); os.makedirs(out, exist_ok=True)
    made = []
    for d in V.catalog():
        name = d["name"]; file = (name if name.split("_")[0] in ("ship", "gun", "logic") else "ship_" + name) + ".py"
        note = NOTES.get(name) or d["note"] or ""
        src = os.path.relpath(d["path"], V.ROOT).replace("\\", "/")
        text = open(d["path"], encoding="utf-8").read().strip() + "\n"
        assert '"""' not in text and "\\" not in text
        open(os.path.join(out, file), "w", encoding="utf-8", newline="\n").write(
            TEMPLATE.format(kind=V.KIND[d["kind"]], kindkey=d["kind"], name=name, rule=d["rule"], note=note, file=file, src=src, text=text))
        made.append(file)
    print(len(made), "個を", out, "に作った")


if __name__ == "__main__":
    main()
