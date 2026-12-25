# Draft for the forum (not posted)

> 下書き（2026年12月23日）。投稿するかどうか、いつするかはユーザーが決める。人の確認がまだなので、「証明した」とは書かず、確認をお願いする形にしてある。

**Suggested title:** B5/S36 in 3D (26 neighbours): a construction of arbitrary counter machines from finitely many cells — looking for reviewers

---

Hi everyone,

I have been working on the 3D rule **B5/S36** (Bays notation 3,6/5, 26 neighbours). I believe any counter machine can be built in it from a **finite** pattern, which would make the rule Turing complete. The argument is partly computer-checked. So far it has only been reviewed with the help of AI (eleven rounds; the fixes after the last round were checked by another AI), not by a human expert, so please treat it as a **claim that needs checking**, not as an established result. I would be very grateful if someone could try to break it.

**What it is built from**

- the period-20 ship that moves 15 cells every 20 generations
- a period-48 gun that starts from 58 cells
- 90-degree collisions in which one ship survives untouched and the other vanishes. A stream of ships from a gun that is crossed by signals a, b, … therefore carries NOR(a, b, …). Because the signal survives, no separate splitter is needed.
- a 4-cell still life, (0,0,1), (1,0,1), (0,1,0), (1,1,0), used as a sliding memory. Its height divided by 15 is the value of the counter. A salvo of 22 ships moves it up by one unit and 2 ships move it down by one unit. A ship crossing at height 0 tests for zero: it is destroyed if the block is there and passes otherwise.

The sliding-block idea is not new; it goes back to Conway and was used by Hickerson and Chapman in 2D. What I think is new is having all of these parts in B5/S36, with a finite starting pattern and a written proof. Related work in another 3D rule: E. J. Mansmann published a period-508 gun in B6/S3578 (https://doi.org/10.5281/zenodo.25093736) and says that counters, register machines and a small halting Turing machine were also built there; those details are not published yet, so I have not compared them.

**What has been checked by computer**

- Collisions: 731 collision types, each with every possible pattern of neighbouring ships and gaps. 730 pass and the failing one is not used.
- Counter: after +1, −1 and the zero test, the module returns to exactly the same state apart from the position of the block.
- Wiring: a lemma shows that any two signal lines can be connected with the required timing. Its finite part (135,000 residue classes for each of 72 cases) was checked exhaustively.
- Layouts: a small compiler turns a program into a layout. For the 22-instruction universal machine U22 (derived from Korec 1996) the layout has 1620 lines and 1660 collisions. Its logic and spacing pass the checks. It has also been run cell by cell from 460,819,402 live cells until it halted, on four inputs (R1, R2) = (1,0), (1,2), (5,2) and (7,3), and on a fifth starting state, found by a computer search, that uses all 22 instructions, for up to 2.3×10^9 generations; all 41, 41, 182, 185 and 379 counter operations and the final values agree with the instruction table. The first four inputs are tiny and their outputs are 0, and the fifth does not encode a program, so these test the wiring rather than computing anything of interest. A sixth run gives U22 the index 323 of a two-operation program that outputs 1 for every argument: it halted with output 1 after 31,023 instructions and 1.67×10^11 generations, and all 28,484 counter operations agree with the instruction table.
- Random machines: 31 random instruction tables were compiled and run from their starting cells. The compiler found a valid layout for 30 of them. All 30 behaved as their tables say (24 halted, 6 do not halt and were followed for ten frames, the basic time slots of the machine). Two of these passed only after I fixed an error in the program that writes the starting pattern; it had stopped with an error message, and none of the other layouts was affected.

**A machine that has been run**

A two-instruction machine (while A > 0: A−−, B++; then halt) was simulated generation by generation, starting from 1,792,009 live cells. The only cells removed were ships that had passed their last collision and ships fired backwards by the guns; neither can meet anything any more. Starting from A = 1, B = 1:

| generation | A | B |
|---|---|---|
| 0 | 1 | 1 |
| by 97,200 | 0 | 1 |
| by 160,800 | 0 | 2 |

The halt signal was seen at generation 240,800. A second layout of the same machine, started with A = 2, B = 1 (1,724,862 cells), reached A = 0, B = 3 by generation 328,400, and its halt signal was seen at generation 413,600. The same layout, changing only the starting heights of the two blocks, also ran correctly from A = 3, B = 2 (halted with 0, 5) and from A = 0, B = 2 (halted with 0, 2). From A = 5, B = 3 it reached 0, 8 by generation 847,200, and its halt signal was seen at generation 922,400. In the 3+2 run, ships were compared with the prediction of the logic 95,149 times in total, with no mismatch. To keep it small, this machine uses a special compact layout that leaves out the circuit that selects between instructions; it is not the output of the general compiler. A machine wired by the general compiler, including the circuit that selects instructions (6,484,547 cells), also computed 1 + 1: it reached A = 0, B = 2 by generation 641,600, and its halt signal was seen at generation 922,400, with no mismatch in 137,235 ship comparisons. The same wiring also computed 2 + 1 (halt signal seen at generation 1,632,800) and 3 + 2 (at 2,304,800). A second machine from the general compiler, which doubles a number (3 instructions, 10,278,691 cells), took 1 to 2, and its halt signal was seen at generation 1,728,800. It also took 2 to 4 (halt signal seen at generation 3,120,800). A machine with 3 counters copied 1 and 2 into two other counters. A machine with 4 counters and 6 instructions (10,543,973 cells) multiplied: it computed 1 × 2 = 2 (halt signal seen at generation 4,368,800) and 2 × 1 = 2 (at 5,280,800). None of these runs had a mismatch.

An AI agent that was given only a data file describing the parts (`search/runs/logic_3-6-5_spec.json.gz`), and none of my code, wrote its own simulator and checks. It reproduced the gun, the 730 collision types and the counter operations (`search/independent`).

**What I would like to know**

1. Is there earlier work on universality of 3D Life-like rules with *finite* patterns? The closest I found is Imai, Oroji and Kubota (arXiv:1803.06514), which is about weak universality in a range-4 rule. In 5,7/6 and 5,6,7/6, infinite periodic walls let 2D Life run between them (following Bays 1987), but that needs infinitely many live cells.
2. Is the period-48 gun, or any other gun in B5/S36, already known?
3. Can you find a gap in the wiring lemma or in the control circuit?

Code, layouts and the proof (in Japanese) are here: https://github.com/y177649/life-game-3d (branch `main`). The main checks can be rerun in about four minutes with `python -X utf8 logic36_verify.py short` in the `search` folder.

AI disclosure: the search programs, the checks and the text were written with the help of Claude (Anthropic).
