"""銃：gun_3-6-5_p48_min80_sym（ルール 3D3,6/5）

銃 1 の対称な形（80 セル）

このファイルだけで形を持っているので、そのまま実行すれば動く（動かす部分は viewer/view_found.py）。
  python viewer/found/gun_3-6-5_p48_min80_sym.py
元のファイル：search/runs/gun_3-6-5_p48_min80_sym.rle3
操作：Space 停止・再開、→ 1 世代（停止中）、R 最初から、+/- 速さ、ドラッグか矢印で回す、ホイールで拡大、F 宇宙船を追う、Esc 終わる。
（viewer/make_found.py が作ったファイル）
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import view_found

NAME = 'gun_3-6-5_p48_min80_sym'
KIND = 'gun'
NOTE = '銃 1 の対称な形（80 セル）'
PATTERN = """\
3D version=1 size=64 pos=27,28,27
x=10 y=8 z=9 rule=3D3,6/5
2o6b2o2$4b2o$3bo2bo$3bo2bo$4b2o2$2o6b2o/2o6b2o2$3b4o$3bo2bo$3bo2bo$3b4o2$2o6b2o2/3$4b2o$4b2o3/$2bo4bo5$2bo4bo/$2b2o2b2o$2bo4bo$4b2o$4b2o$2bo4bo$2b2o2b2o/3b4o$3bo2bo$2b2o2b2o3$2b2o2b2o$3bo2bo$3b4o!
"""

if __name__ == "__main__":
    view_found.play(NAME, KIND, NOTE, PATTERN)
