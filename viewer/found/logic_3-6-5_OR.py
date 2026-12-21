"""論理回路：logic_3-6-5_OR（ルール 3D3,6/5）

論理ゲート OR（銃と「片方だけ無傷で残る衝突」で作った回路）

このファイルだけで形を持っているので、そのまま実行すれば動く（動かす部分は viewer/view_found.py）。
  python viewer/found/logic_3-6-5_OR.py
元のファイル：search/runs/logic_3-6-5_OR.rle3
操作：Space 停止・再開、→ 1 世代（停止中）、R 最初から、+/- 速さ、ドラッグか矢印で回す、ホイールで拡大、F 宇宙船を追う、Esc 終わる。
（viewer/make_found.py が作ったファイル）
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import view_found

NAME = 'logic_3-6-5_OR'
KIND = 'logic'
NOTE = '論理ゲート OR（銃と「片方だけ無傷で残る衝突」で作った回路）'
PATTERN = """\
3D version=1 size=32 pos=-276,-276,-276
x=463 y=11 z=583 rule=3D3,6/5
2$396b4o$396b4o$396b4o$396b4o/$397b2o2$395bob2obo$395bob2obo2$397b2o/3$397b2o$397b2o/$395bob2obo2$395bo4bo$395bo4bo2$395bob2obo2/$395bo4bo5$395bo4bo/397b2o$395b2o2b2o$395bo4bo$394bo2b2o2bo$394bo2b2o2bo$395bo4bo$395b2o2b2o$397b2o/396b4o$396bo2bo$394b3o2b3o$394bo6bo$394bo6bo$394b3o2b3o$396bo2bo$396b4o3/396b4o$396bo2bo$394b3o2b3o$394bo6bo$394bo6bo$394b3o2b3o$396bo2bo$396b4o/397b2o$395b2o2b2o$395bo4bo$394bo2b2o2bo$394bo2b2o2bo$395bo4bo$395b2o2b2o$397b2o/$395bo4bo5$395bo4bo2/$395bob2obo2$395bo4bo$395bo4bo2$395bob2obo/3$397b2o$397b2o2/2$396b4o$396bo2bo$396bo2bo$396b4o/2$397b2o$396bo2bo$396bo2bo$397b2o42/2$336b4o$336b4o$336b4o$336b4o/$337b2o2$335bob2obo$335bob2obo2$337b2o/3$337b2o$337b2o/$335bob2obo2$335bo4bo$335bo4bo2$335bob2obo2/$335bo4bo5$335bo4bo/337b2o$335b2o2b2o$335bo4bo$334bo2b2o2bo$334bo2b2o2bo$335bo4bo$335b2o2b2o$337b2o/336b4o$336bo2bo$334b3o2b3o$334bo6bo$334bo6bo$334b3o2b3o$336bo2bo$336b4o3/336b4o$336bo2bo$334b3o2b3o$334bo6bo$334bo6bo$334b3o2b3o$336bo2bo$336b4o/337b2o$335b2o2b2o$335bo4bo$334bo2b2o2bo$334bo2b2o2bo$335bo4bo$335b2o2b2o$337b2o/$335bo4bo5$335bo4bo2/$335bob2obo2$335bo4bo56b2o$335bo4bo56b2o2$335bob2obo/3$337b2o$337b2o2/2$336b4o57b2o$336bo2bo56bo2bo$336bo2bo56bo2bo$336b4o57b2o/2$337b2o57b4o$336bo2bo56bo2bo$336bo2bo56bo2bo$337b2o57b4o2/396bo2bo$395bo4bo$394bo6bo$397b2o$397b2o$394bo6bo$395bo4bo$396bo2bo/395bob2obo$394bob4obo$395bob2obo$394b3o2b3o$394b3o2b3o$395bob2obo$394bob4obo$395bob2obo/395b2o2b2o$394bo2b2o2bo$394bo6bo$395bo4bo$395bo4bo$394bo6bo$394bo2b2o2bo$395b2o2b2o/2$396bo2bo3$396bo2bo/2$396bo2bo3$396bo2bo/395b2o2b2o$394bo2b2o2bo$394bo6bo$395bo4bo$395bo4bo$394bo6bo$394bo2b2o2bo$395b2o2b2o/395bob2obo$394bob4obo$395bob2obo$394b3o2b3o$394b3o2b3o$395bob2obo$394bob4obo$395bob2obo/396bo2bo$395bo4bo$394bo6bo$397b2o$397b2o$394bo6bo$395bo4bo$396bo2bo2/2$396b4o$396bo2bo$396bo2bo$396b4o/2$397b2o$396bo2bo$396bo2bo$397b2o14/3$337b2o$337b2o7/2$336b4o$336b4o$336b4o$336b4o2/2$336b4o$336bo2bo$336bo2bo$336b4o/2$337b2o$336bo2bo$336bo2bo$337b2o5/453b2o6b2o2$457b2o$456bo2bo$456bo2bo$457b2o2$453b2o6b2o/453b2o6b2o2$456b4o$456bo2bo$456bo2bo$456b4o2$453b2o6b2o2/3$457b2o$457b2o/$455bob2obo2$455bo4bo$455bo4bo2$455bob2obo2/$455bo4bo5$455bo4bo/457b2o$455b2o2b2o$455bo4bo$454bo2b2o2bo$454bo2b2o2bo$455bo4bo$455b2o2b2o$457b2o/456b4o$456bo2bo$454b3o2b3o$454bo6bo$454bo6bo$454b3o2b3o$456bo2bo$456b4o3/456b4o$456bo2bo$454b3o2b3o$454bo6bo$454bo6bo$454b3o2b3o$456bo2bo$456b4o/457b2o$455b2o2b2o$455bo4bo$454bo2b2o2bo$454bo2b2o2bo$455bo4bo$455b2o2b2o$457b2o/$455bo4bo5$455bo4bo2/$455bob2obo2$455bo4bo$455bo4bo2$455bob2obo/3$457b2o$457b2o2/2$456b4o$456bo2bo$456bo2bo$456b4o/2$457b2o$456bo2bo$456bo2bo$457b2o435/4$8b2o2b2o3$8b2o2b2o/$b2o$b2o$8bo4bo$7bo6bo$7bo6bo$7bo6bo$7bo6bo$8bo4bo$b2o$b2o/2$8bo4bo$10b2o$b2o4bo6bo4b2o$o20bo$o20bo$b2o4bo6bo4b2o$10b2o$8bo4bo/$8b2o2b2o$7bo6bo$b2o4bo6bo4b2o$o2bo14bo2bo$7bo6bo$7bo6bo$o2bo14bo2bo$b2o4bo6bo4b2o$7bo6bo$8b2o2b2o/2$7bo6bo$o20bo$7bo6bo$o3bo2bo6bo2bo3bo$o3bo2bo6bo2bo3bo$7bo6bo$o20bo$7bo6bo/2$7bo6bo$o20bo$7bo6bo$o3bo2bo6bo2bo3bo$o3bo2bo6bo2bo3bo$7bo6bo$o20bo$7bo6bo/$8b2o2b2o$7bo6bo$b2o4bo6bo4b2o$o2bo14bo2bo$7bo6bo$7bo6bo$o2bo14bo2bo$b2o4bo6bo4b2o$7bo6bo$8b2o2b2o/2$8bo4bo$10b2o$b2o4bo6bo4b2o$o20bo$o20bo$b2o4bo6bo4b2o$10b2o$8bo4bo/$b2o$b2o$8bo4bo$7bo6bo$7bo6bo$7bo6bo$7bo6bo$8bo4bo$b2o$b2o/4$8b2o2b2o3$8b2o2b2o!
"""

if __name__ == "__main__":
    view_found.play(NAME, KIND, NOTE, PATTERN)
