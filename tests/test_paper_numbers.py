"""論文（docs/paper/）の表と本文の数が、保存した記録（search/runs/）と合っているか。日本語版と英語版で、大きい数が同じか"""
import json
import os
import re

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); RUNS = os.path.join(ROOT, "search", "runs")
MACHINE = {"compact 1": ("addmachine", "addmachine_layout"), "compact 2": ("addmachine", "addmachine_layout_b"), "move": ("move", "move_layout"), "double": ("double", "double_layout"), "copy": ("copy", "copy_layout"), "multiply": ("mul", "mul_layout")}


def paper(n):
    return open(os.path.join(ROOT, "docs", "paper", n), encoding="utf8").read()


def record(n):
    return json.load(open(os.path.join(RUNS, f"logic_3-6-5_{n}.json"), encoding="utf8"))


def rows(tex):
    """表の行を、欄の一覧にする。3 桁ごとの空きと、文字の飾りを外す"""
    out = []
    for l in tex.replace("\\bottomrule", "").split("\\\\"):
        if "&" in l:
            out.append([re.sub(r"\\textsf\{(\w+)\}", r"\1", c).replace("\\,", "").replace("$", "").strip() for c in l.split("&")])
    return out


def vec(s):
    return [int(x) for x in s.strip("()").split(",")]


def halt(x):
    """止まった合図を見た世代。15 枠とも宇宙船がいたことも確かめる"""
    h = x["halt"]
    if isinstance(h, list):
        g, l = h; assert any(v[1] for v in l.values()) and all(v[0] == 15 and v[1] in (0, 15) for v in l.values()); return g
    if "lines" in h:
        assert all(v[:2] == [15, 15] for v in h["lines"].values()); return h["gen"]
    assert h["slots"] == h["ships"] == 15 and h["ships_at_start"] == 0; return h["gen"]


@pytest.mark.parametrize("row", rows(paper("rows_runs.tex")), ids=lambda r: r[0] + r[1])
def test_runs_table(row):
    from logic36_logic import read_layout, reference
    name, start, end, want, seen, ships = row; m, layout = MACHINE[name]; s = vec(start); w = [f"{m}_run_" + "_".join(map(str, s[:k])) for k in range(len(s), 0, -1)]; n = next(x for x in w if os.path.exists(os.path.join(RUNS, f"logic_3-6-5_{x}.json"))); x = record(n)
    assert x["start"] == s and x["layout"].endswith(f"_{layout}.json.gz") and x["counts"][-1][1] == vec(end) == vec(want) and halt(x) == int(seen)
    assert ("compared" not in x) if ships == "--" else (x["compared"] == int(ships) and x["mismatches"] == 0)
    c, _, j = reference(read_layout(os.path.join(RUNS, f"logic_3-6-5_{layout}.json.gz"))["prog"], s, 10 ** 5); assert j == "H" and c == vec(want)


def test_u22_tables():
    from logic36_logic import read_layout, reference
    import glob
    import gzip
    prog = read_layout(os.path.join(RUNS, "logic_3-6-5_u22_layout.json.gz"))["prog"]; by = {tuple(x["start"]): x for x in [json.load((gzip.open if p.endswith(".gz") else open)(p, "rt", encoding="utf8")) for p in glob.glob(os.path.join(RUNS, "logic_3-6-5_u22_run_*.json*"))] + [record("u22_cloud_1_2")]}
    r = rows(paper("rows_u22.tex")); assert len(r) == len(by)
    for start, end, kinds, ops, seen, ships in r:
        x = by[tuple(vec(start))]; c, tr, j = reference(prog, vec(start), 10 ** 6); assert j == "H" and c == vec(end) == x["counts"][-1][1] and len(set(tr)) == int(kinds) and len(x["counts"]) - 1 == int(ops)
        assert halt(x) == int(seen) and x["compared"] == int(ships) and x["mismatches"] == 0 and x["start_cells"] == 460819402
    L = record("u22_logic_runs")["results"]
    for n in ("paper_ja.tex", "paper_en.tex"):
        t = paper(n); i = t.index("{tab:u22}\n"); r = rows(t[t.index("\\midrule", i) + 8:t.index("\\end{tabular}", i)]); assert len(r) == len(L)
        for (start, done, kinds, frames, ops, out, ok), x in zip(r, L):
            assert vec(start) == x["start"] and [int(done), int(kinds), int(frames), int(ops), int(out)] == [x["instructions"], x["kinds"], x["frames"], x["operations"], x["circuit"][0]] and x["same_registers"] and x["same_operations"]


def test_late_operation_numbers():
    """-1 をした直後に止まる機械 dechalt の、本文に書いた世代"""
    for n in ("paper_ja.tex", "paper_en.tex"):
        t = paper(n).replace("\\,", "")
        for s in ("1_0", "3_0", "0_0"):
            x = record(f"dechalt_run_{s}"); assert x["mismatches"] == 0 and len(x["counts"]) == 2 and halt(x) < x["counts"][1][0]
            for v in (halt(x), x["counts"][1][0]):
                assert str(v) in t, (n, v)
        assert "211936" in t


@pytest.mark.parametrize("ja,en", [("paper_ja.tex", "paper_en.tex"), ("appendix_ja.tex", "appendix_en.tex")])
def test_same_numbers_in_both_languages(ja, en):
    """1,000 以上の数と小数が、日本語版と英語版で同じ（図の大きさ、文献、コミットの番号と、「〜万」「〜 million」は除く）"""
    def big(n):
        t = re.sub(r"\\(includegraphics|texttt|url|cite|ref|label|bibitem|usepackage|documentclass|geometry)(\[[^\]]*\])?\{[^}]*\}", " ", paper(n)).replace("\\,", "").replace("{,}", ""); t = re.sub(r"[\d.]+ *[万億]", " ", t); t = t[t.find("\\begin{abstract}") if "\\begin{abstract}" in t else 0:]
        return {x for x in re.findall(r"(?<![\w.])\d+(?:\.\d+)?", t) if float(x) >= 1000}
    a, b = big(ja), big(en); assert a == b, ("日本語だけ", sorted(a - b), "英語だけ", sorted(b - a))


def test_layout_and_check_numbers():
    """本文に書いた、配置の大きさ、はじめのセルの数、まわりの全部のセルを比べた回数"""
    from logic36_logic import halt_wait, read_layout
    T = [paper(n).replace("\\,", "") for n in ("paper_ja.tex", "paper_en.tex")]; want = {str(48 * 76800): None, "1200": None}
    for n in ("u22", "dechalt"):
        D = read_layout(os.path.join(RUNS, f"logic_3-6-5_{n}_layout.json.gz")); want.update({str(len(D["L"])): None, str(len(D["kill"])): None}); assert D["N"] == {"u22": 76800, "dechalt": 4800}[n]
        if n == "dechalt":
            assert halt_wait(D) == 211936
    s = record("u22_run_1_0")["second_run"]; assert s["mismatches"] == 0; want.update({str(s["local_board_checks"]): None, str(s["local_board_cells"]): None, "460819402": None}); s = record("u22_run_all"); assert s["finished"] and s["kinds"] == 22 and s["compared_times"] == 97; want.update({str(s["local_board_checks"]): None, str(s["local_board_cells"]): None})
    want.update({str(record(n)["start_cells"]): None for n in ("copy_run_1", "double_run_1", "mul_run_1_2", "addmachine_run_1_1")})
    for t in T:
        for k in want:
            assert re.search(rf"(?<!\d){k}(?!\d)", t), k
    q = record("random_runs")["total"]; assert (q["machines"], q["passed"], q["failed"], q["not_wired"], q["halting"]) == (31, 30, 0, 1, 24) and q["instructions"] == [2, 3, 4, 5, 6] and all(re.search(rf"(?<!\d){q['compared']}(?!\d)", t) for t in T)
    log = open(os.path.join(RUNS, "logic_3-6-5_u22_board_compare.txt"), encoding="utf8").read().strip().split("\n")[1:]; assert log[-1].startswith("世代 1200 ") and all("★ 全部のセルが同じ" in l for l in log)
