# Life Game 3D: Conway's Game of Life on a Three-Dimensional Lattice

[![README-English](https://img.shields.io/badge/README-English-blue?style=flat-square)](./README.md)
[![README-日本語](https://img.shields.io/badge/README-日本語-blue?style=flat-square)](./README.ja.md)
[![License: MIT](https://img.shields.io/github/license/y177649/life-game-3d?style=flat-square)](./LICENSE)
[![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)](#)

For **where everything is**, see [docs/MAP.md](docs/MAP.md) (repository map, in Japanese); for the current status, see [docs/STATUS.md](docs/STATUS.md).

## Abstract

This repository provides a minimal implementation of Conway's Game of Life and its extension to a three-dimensional lattice of 40 × 40 × 40 cells with periodic boundary conditions. Applying the two-dimensional rule B3/S23 directly to the 26-cell Moore neighborhood leads to unbounded growth: a 12³ seed region expands to approximately 10⁴ live cells within a few dozen generations. In contrast, the rule 4555 (B5/S45) proposed by Bays (1987) reproduces the qualitative behavior of the two-dimensional Game of Life: a random initial configuration grows transiently and then decays to a small population of still lifes and oscillators. We further reconstruct the 10-cell, period-4 glider of rule 4555 by exhaustive search under the constraints stated in the original paper, and visualize four such gliders on the torus. A GPU soup search over Bays' rules has also found four new spaceships and two glider guns in rule 3D3,6/5 (Sections 4.5 and 4.6).

| B3/S23 in 3D (unbounded growth) | B5/S45 (Bays 4555) | Bays 4555 gliders |
|---|---|---|
| ![explode](docs/images/explode.png) | ![balanced](docs/images/balanced.png) | ![glider](docs/images/glider.png) |

## 1. Introduction

The Game of Life, devised by John Horton Conway in 1970, is a two-dimensional cellular automaton in which each cell is either alive or dead and is updated synchronously according to the number of live cells among its eight neighbors. Its rule, B3/S23, yields a rich repertoire of structures (still lifes, oscillators and gliders) while random initial configurations neither grow without bound nor die out immediately.

A natural question is whether this balance survives in higher dimensions. Bays (1987) addressed this question for three dimensions and defined a rule to be a *Game of Life candidate* if, roughly,

1. random initial configurations do not grow without bound, and
2. a glider exists and emerges spontaneously from random initial configurations.

Of the rules he investigated, only 4555 and 5766 met both conditions. The present work implements the two-dimensional rule, its naive three-dimensional counterpart, and Bays' rule 4555, so that their behavior can be compared directly.

## 2. Model

Let $s_t(\mathbf{x}) \in \{0, 1\}$ denote the state of cell $\mathbf{x}$ at generation $t$, and let $n_t(\mathbf{x})$ be the number of live cells in its Moore neighborhood (8 cells in 2D, 26 cells in 3D). For a rule with birth set $B$ and survival set $S$,

$$
s_{t+1}(\mathbf{x}) =
\begin{cases}
1 & \text{if } s_t(\mathbf{x}) = 0 \text{ and } n_t(\mathbf{x}) \in B, \\
1 & \text{if } s_t(\mathbf{x}) = 1 \text{ and } n_t(\mathbf{x}) \in S, \\
0 & \text{otherwise.}
\end{cases}
$$

| Script | Dimension | Rule | Initial configuration |
|---|---|---|---|
| `viewer/lifegame2d.py` | 2D, 40² | B3/S23 | User-drawn, or random at 25% density |
| `viewer/lifegame3d_explode.py` | 3D, 40³ | B3/S23 | Random at 30% density in a central 12³ region |
| `viewer/lifegame3d_balanced.py` | 3D, 40³ | B5/S45 (Bays 4555) | Random at 20% density over the whole lattice |
| `viewer/lifegame3d_glider.py` | 3D, 40³ | B5/S45 (Bays 4555) | Four gliders in non-colliding positions |
| `viewer/lifegame3d_gun.py` | 3D, unbounded (100³ shown) | B5/S36 | Glider gun 1 (212 cells, §4.6) |
| `viewer/view_found.py` | 3D, unbounded | per file | Pick any of the 21 found patterns (ships, guns, logic circuits) from a list |

In Bays' notation $E_l E_u F_l F_u$, a live cell survives if $E_l \le n \le E_u$ and a dead cell becomes alive if $F_l \le n \le F_u$; thus 4555 corresponds to $S = \{4, 5\}$ and $B = \{5\}$.

## 3. Methods

### 3.1 Neighbor counting

The lattice is stored as a NumPy array. The sum over the 3 × 3 × 3 box is obtained by shifting the array by ±1 along each axis with `np.roll` and accumulating, which requires 6 shifts instead of 26. Subtracting the cell's own state yields $n_t(\mathbf{x})$. The two-dimensional version uses the same procedure on a 3 × 3 box. All cells are updated synchronously: the current lattice is read only, and the next generation is written to a new array.

### 3.2 Boundary conditions

The original definitions assume an infinite lattice, which must be approximated on a finite grid. We use periodic boundaries (a torus) in both 2D and 3D. Under a fixed "dead exterior" boundary, cells on the border have fewer neighbors (2D: 8 in the interior, 5 on edges, 3 at corners; 3D: 26 in the interior, 17 on faces, 11 on edges, 7 at corners), which introduces a spurious boundary region and destroys gliders that reach it. On a torus every cell has an identical neighborhood. The two boundary conditions produce identical evolution as long as all activity remains at least two cells away from the border.

### 3.3 Glider reconstruction

Figure 8 of Bays (1987) depicts the glider of rule 4555 as a perspective drawing, from which exact coordinates cannot be read reliably. The text states that the glider consists of 10 cells, has period 4, and after one period is displaced by one cell along each of two axes and not at all along the third (giving 12 possible directions). We exhaustively searched for configurations satisfying these constraints together with features visible in the figure (a thickness of two cells and mirror symmetry). The search yielded a single glider, observed in four phases and four orientations:

```
x=0      x=1      x=2      x=3        (cross-sections: y vertical, z horizontal)
##.      ..#      ..#      ##.
...      ##.      ##.      ...
```

### 3.4 Visualization

Rendering is implemented without a 3D library: lattice coordinates are rotated and projected with a perspective transform, and cells are drawn as squares in back-to-front order (painter's algorithm). Interior cells whose six face-neighbors are all alive are culled.

## 4. Results

### 4.1 B3/S23 in three dimensions

With 26 neighbors, the birth condition $n = 3$ is satisfied far more often than in 2D. A random seed of 12³ cells at 30% density expands to approximately 10,000 live cells within a few dozen generations and continues to evolve chaotically.

### 4.2 Bays 4555

With the whole lattice seeded at 20% density, a typical run evolves as follows (values vary between runs):

| Generation | Live cells |
|---|---|
| 1 | ≈ 14,700 |
| 25 | ≈ 5,500 |
| 50 | ≈ 1,100 |
| 75 | ≈ 170 |
| ≥ 100 | ≈ 65 (oscillators remain) |

The population first grows and becomes disordered, then decays until a small number of still lifes and oscillators remain, which is qualitatively the same trajectory as a random configuration under the 2D Game of Life.

### 4.3 Comparison with other rules

An exhaustive sweep over combinations of birth and survival counts on the 40³ lattice showed that most rules either froze rapidly or remained disordered while occupying 20–30% of the lattice. For example, B5/S2-4, B5/S3-5 and B6-7/S2-4 remained active indefinitely, whereas B6/S2-4 and B8-9/S3-6 froze within a few dozen generations. Among the rules examined, 4555 most closely exhibited the transient growth followed by stabilization characteristic of the Game of Life.

### 4.4 Gliders

On the 40³ torus each glider returns to its initial position after 160 generations. The four gliders in `viewer/lifegame3d_glider.py` are placed so that they do not collide within 1,000 generations. No glider emerged spontaneously in 30 runs of 300 generations from random lattice-wide seeds, nor in 20,000 runs of 40 generations from small seeds of 3–4 cells per side. This is consistent with Bays (1987), who reported only a single observed glider.

### 4.5 New spaceships in other Bays rules

A GPU soup search over the 18 rules from Bays' papers (about 17–45 million symmetric soups per rule; code in `search/`) found four spaceships not present in Bays' papers, in Bentley's SAT catalogue, on the ConwayLife forum or on LifeWiki: a period-14 2c/7 glide-reflective ship and a period-8 c/2 ship in 3D5,7/6 (B6/S57), a period-4 c/4 ship in 3D2,5/5 (B5/S25), and a period-8 (0,1,1)c/2 ship in 3D5,8/5 (B5/S58). They were reported on the ConwayLife forum on 10 December 2026 (https://conwaylife.com/forums/viewtopic.php?t=7605). Patterns, rule ranges and smaller results (known gliders with tagalongs) are in `search/ships/` and `search/README.md`.

### 4.6 Glider guns in 3D3,6/5

The same soup search found two glider guns in 3D3,6/5 (B5/S36), one of the rules for which Bays (2006) reported a glider. Both formed naturally from symmetric random soups. Each has period 48 and emits one spaceship in each of two opposite directions every 48 generations. The spaceship is the same for both guns: period 20, displacement (0,0,15) per period (3c/4 orthogonal), 36 to 252 cells depending on the phase.

| Gun | Found | Cells | Bounding box | Output | Pattern |
|---|---|---|---|---|---|
| 1 | 12 Dec 2026 | 212 | 10 × 16 × 39 | 1 ship each way along z | `search/runs/gun_3-6-5_p288_core.rle3` |
| 2 | 13 Dec 2026 | 128 | 12 × 12 × 12 | 1 ship each way along x | `search/runs/gun_36_5_p96_c34_1.rle3` |

The two guns have different engines. Both were checked in unbounded space with a simulator written separately from the search code (the core repeats every 48 generations, and the population grows by exactly 1152 and 1088 cells every 240 generations), and in Golly 5.1's 3D.lua, whose results matched ours at every generation compared. The spaceship alone is in `search/runs/ship_3-6-5_p20_3c4.rle3`. We found no earlier report of a gun in this rule or of this spaceship. The guns were reported on the ConwayLife forum on 15 December 2026 (https://conwaylife.com/forums/viewtopic.php?t=7613). Details are in `docs/RESEARCH_LOG.md` (Japanese).

Gun 1 can be made much smaller by deleting cells: a mirror-symmetric version with 80 cells (`search/runs/gun_3-6-5_p48_min80_sym.rle3`) and an asymmetric version with 58 cells (`search/runs/gun_3-6-5_p48_min58.rle3`), both in a 10 × 8 × 9 box, work in the same way (period 48, population growth of exactly 1152 every 240 generations over 1,500 generations). In gun 2, no cell, mirror pair or connected group can be deleted.

### 4.7 Computing machines in 3D3,6/5 (proof under review)

Using the 58-cell version of gun 1 (§4.6) and its spaceship, we describe a construction that turns any counter machine and input into a pattern with **finitely many** live cells that simulates it in B5/S36. If the proof is correct, the rule is Turing complete. **No human expert has verified the proof yet**; it has been checked only by computer programs and with the help of AI systems. Comments and corrections are welcome.

- Machines run from their starting cells until they halt: 1 + 1, 2 + 1, 3 + 2, doubling, copying, small multiplications, and a universal machine with 22 instructions on six inputs (about 4.6 × 10⁸ starting cells). One of them is the index (323) of a small program that outputs 1; that run took about 1.67 × 10¹¹ generations.
- Manuscript (LaTeX): [English](docs/paper/paper_en.tex), [Japanese](docs/paper/paper_ja.tex). Longer proof in Japanese: [docs/PROOF_TURING.md](docs/PROOF_TURING.md).
- Guide for reviewers, with the commands that repeat the checks (in Japanese): [docs/REVIEW_GUIDE.md](docs/REVIEW_GUIDE.md).
- Explanatory videos (in Japanese): [release `video-1plus1`](https://github.com/y177649/life-game-3d/releases/tag/video-1plus1).

## 5. Limitations

- **Finite lattice.** All results are reported for a 40³ torus only.
- **Stochastic initial conditions.** The scripts do not fix a random seed, so the values in Section 4 are representative of individual runs rather than averages over a controlled ensemble.
- **Glider reconstruction.** The glider was reconstructed from the constraints stated in the text of Bays (1987), not from published coordinates.
- **Rule sweep.** The rule comparison in Section 4.3 was a qualitative assessment and is not included as a script in this repository.
- **Glider guns.** Gun 2 cannot be made smaller by deleting cells. Gun 1 was reduced only by deleting cells, not by redesigning its catalysts.

## 6. Usage

### Requirements

- Python 3
- NumPy
- Pygame

### Installation

```
git clone https://github.com/y177649/life-game-3d.git
cd life-game-3d
pip install -r requirements.txt
```

### Running

```
python viewer/lifegame2d.py
python viewer/lifegame3d_explode.py
python viewer/lifegame3d_balanced.py
python viewer/lifegame3d_glider.py
python viewer/lifegame3d_gun.py
python viewer/view_found.py      # pick a found pattern from a list (add part of a name to open it directly, e.g. p80)
python viewer/found/gun_3-6-5_p80_min48.py   # one runnable file per found pattern (21 in viewer/found/)
```

On Windows, use `py` instead of `python` if the latter is not on your PATH.

### Controls

| Input | 2D | 3D |
|---|---|---|
| `Space` | Start / pause | Start / pause (runs on launch) |
| `N` | Advance one generation (while paused) | – |
| `R` | Random configuration | Re-seed |
| `C` | Clear | – |
| `+` / `-` | Decrease / increase the update interval | – |
| Left drag | Set cells alive | Rotate the view |
| Right drag | Set cells dead | – |
| Arrow keys | – | Rotate the view |
| `Esc` | Quit | Quit |

### Repository structure

```
life-game-3d/
├── viewer/                  # Interactive viewers
│   ├── lifegame2d.py        # 2D Game of Life (B3/S23)
│   ├── lifegame3d_explode.py # 3D, rule B3/S23
│   ├── lifegame3d_balanced.py # 3D, rule B5/S45 (Bays 4555)
│   ├── lifegame3d_glider.py # 3D, four Bays 4555 gliders
│   ├── lifegame3d_gun.py    # 3D, glider gun in B5/S36
│   └── view3d.py            # Shared update and rendering code for 3D
├── search/                  # Spaceship and glider-gun search code, found ships (see search/README.md)
├── tests/                   # Tests (pytest; no GPU needed)
├── docs/                    # images/ (screenshots), STATUS.md (current status) and RESEARCH_LOG.md (research notes, Japanese)
├── requirements.txt
├── CITATION.cff
└── LICENSE
```

## References

1. Gardner, M. (1970). Mathematical Games: The fantastic combinations of John Conway's new solitaire game "life". *Scientific American*, 223(4), 120–123.
2. Bays, C. (1987). Candidates for the Game of Life in Three Dimensions. *Complex Systems*, 1(3), 373–400.
3. Bays, C. (2006). A Note About the Discovery of Many New Rules for the Game of Three-Dimensional Life. *Complex Systems*, 16(4).

## Acknowledgments

This project originated from the article "Part 1: Life Game" (Python + Pygame) in *Nikkei Software*, July 2019 issue, and extends it to three dimensions. The article's code is not included in this repository; the two-dimensional implementation was written independently.

## Citation

If you use this software, please cite it using the metadata in [`CITATION.cff`](./CITATION.cff).

## License

This project is released under the [MIT License](./LICENSE).
