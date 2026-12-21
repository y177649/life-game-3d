"""銃：gun_3-6-5_p80_min48（ルール 3D3,6/5）

周期 80 の銃の候補（48 セル）。80 世代ごとに左右へ 1 隻ずつ宇宙船を出す

このファイルだけで形を持っているので、そのまま実行すれば動く（動かす部分は viewer/view_found.py）。
  python viewer/found/gun_3-6-5_p80_min48.py
元のファイル：search/runs/gun_3-6-5_p80_min48.rle3
操作：Space 停止・再開、→ 1 世代（停止中）、R 最初から、+/- 速さ、ドラッグか矢印で回す、ホイールで拡大、F 宇宙船を追う、Esc 終わる。
（viewer/make_found.py が作ったファイル）
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import view_found

NAME = 'gun_3-6-5_p80_min48'
KIND = 'gun'
NOTE = '周期 80 の銃の候補（48 セル）。80 世代ごとに左右へ 1 隻ずつ宇宙船を出す'
PATTERN = """\
3D version=1 size=64 pos=26,26,26
x=12 y=12 z=12 rule=3D3,6/5
4$5b2o$4b4o$4b4o$5b2o/3$5b2o2$3bo4bo$3bo4bo2$5b2o/3$4bo2bo$3bo4bo$5b2o$5b2o$3bo4bo$4bo2bo8/2o8b2o11$2o8b2o/o10bo$bo8bo9$bo8bo$o10bo!
"""

if __name__ == "__main__":
    view_found.play(NAME, KIND, NOTE, PATTERN)
