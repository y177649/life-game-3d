"""論理回路：logic_3-6-5_counter_plus（ルール 3D3,6/5）

カウンタの +1：宇宙船を当てて静物を 15 マス動かす（数を 1 増やす）

このファイルだけで形を持っているので、そのまま実行すれば動く（動かす部分は viewer/view_found.py）。
  python viewer/found/logic_3-6-5_counter_plus.py
元のファイル：search/runs/logic_3-6-5_counter_plus.rle3
操作：Space 停止・再開、→ 1 世代（停止中）、R 最初から、+/- 速さ、ドラッグか矢印で回す、ホイールで拡大、F 宇宙船を追う、Esc 終わる。
（viewer/make_found.py が作ったファイル）
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import view_found

NAME = 'logic_3-6-5_counter_plus'
KIND = 'logic'
NOTE = 'カウンタの +1：宇宙船を当てて静物を 15 マス動かす（数を 1 増やす）'
PATTERN = """\
3D version=1 size=100 pos=2,2,2
x=16 y=14 z=96 rule=3D3,6/5
5$9b4o$9bo2bo$7b2ob2ob2o$7bob4obo$7bob4obo$7b2ob2ob2o$9bo2bo$9b4o/4$9bo2bo$8bo4bo$7bo6bo$6bo8bo3$6bo8bo$7bo6bo$8bo4bo$9bo2bo/4$9bo2bo3$6bo8bo3$6bo8bo3$9bo2bo/6$8bo4bo5$8bo4bo/6$8bo4bo5$8bo4bo/4$9bo2bo3$6bo8bo3$6bo8bo3$9bo2bo/4$9bo2bo$8bo4bo$7bo6bo$6bo8bo3$6bo8bo$7bo6bo$8bo4bo$9bo2bo/5$9b4o$9bo2bo$7b2ob2ob2o$7bob4obo$7bob4obo$7b2ob2ob2o$9bo2bo$9b4o3/8$10b2o$10b2o/7$9bo2bo3$9bo2bo/6$9bo2bo$8bo4bo3$8bo4bo$9bo2bo/6$9bo2bo$8bo4bo3$8bo4bo$9bo2bo/6$10b2o$9bo2bo$8bob2obo$8bob2obo$9bo2bo$10b2o14/3$3b2o$3b2o5/$3b2o$2bo2bo$bob2obo$bob2obo$2bo2bo$3b2o/$2bo2bo$bo4bo3$bo4bo$2bo2bo/2bo2bo$bo4bo$o6bo3$o6bo$bo4bo$2bo2bo/2bo2bo2$o6bo3$o6bo2$2bo2bo/3b2o3$o6bo$o6bo3$3b2o/3b2o3$o6bo$o6bo3$3b2o/2bo2bo2$o6bo3$o6bo2$2bo2bo/2bo2bo$bo4bo$o6bo3$o6bo$bo4bo$2bo2bo/$2bo2bo$bo4bo3$bo4bo$2bo2bo/$3b2o$2bo2bo$bob2obo$bob2obo$2bo2bo$3b2o14/8$7b2o$7b2o2/8$7b2o$7b2o/8$7b2o$7b2o4/6$6bo2bo$5bo4bo3$5bo4bo$6bo2bo/6$7b2o$6bo2bo$5bob2obo$5bob2obo$6bo2bo$7b2o31/8$8b2o$8b2o!
"""

if __name__ == "__main__":
    view_found.play(NAME, KIND, NOTE, PATTERN)
