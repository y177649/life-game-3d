# Life Game 3D: Conway's Game of Life on a Three-Dimensional Lattice

[![README-English](https://img.shields.io/badge/README-English-blue?style=flat-square)](./README.md)
[![README-日本語](https://img.shields.io/badge/README-日本語-blue?style=flat-square)](./README.ja.md)
[![License: MIT](https://img.shields.io/github/license/y177649/life-game-3d?style=flat-square)](./LICENSE)
[![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)](#)

## Abstract

This repository provides a minimal implementation of Conway's Game of Life and its extension to a three-dimensional lattice of 40 × 40 × 40 cells with periodic boundary conditions. Applying the two-dimensional rule B3/S23 directly to the 26-cell Moore neighborhood leads to unbounded growth: a 12³ seed region expands to approximately 10⁴ live cells within a few dozen generations. In contrast, the rule 4555 (B5/S45) proposed by Bays (1987) reproduces the qualitative behavior of the two-dimensional Game of Life: a random initial configuration grows transiently and then decays to a small population of still lifes and oscillators. We further reconstruct the 10-cell, period-4 glider of rule 4555 by exhaustive search under the constraints stated in the original paper, and visualize four such gliders on the torus.

| B3/S23 in 3D (unbounded growth) | B5/S45 (Bays 4555) | Bays 4555 gliders |
|---|---|---|
| ![explode](screenshot_explode.png) | ![balanced](screenshot_balanced.png) | ![glider](screenshot_glider.png) |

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
| `lifegame2d.py` | 2D, 40² | B3/S23 | User-drawn, or random at 25% density |
| `lifegame3d_explode.py` | 3D, 40³ | B3/S23 | Random at 30% density in a central 12³ region |
| `lifegame3d_balanced.py` | 3D, 40³ | B5/S45 (Bays 4555) | Random at 20% density over the whole lattice |
| `lifegame3d_glider.py` | 3D, 40³ | B5/S45 (Bays 4555) | Four gliders in non-colliding positions |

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

On the 40³ torus each glider returns to its initial position after 160 generations. The four gliders in `lifegame3d_glider.py` are placed so that they do not collide within 1,000 generations. No glider emerged spontaneously in 30 runs of 300 generations from random lattice-wide seeds, nor in 20,000 runs of 40 generations from small seeds of 3–4 cells per side. This is consistent with Bays (1987), who reported only a single observed glider.

### 4.5 New spaceships in other Bays rules

A GPU soup search over the 18 rules from Bays' papers (about 17–45 million symmetric soups per rule; code in `search/`) found four spaceships not present in Bays' papers, in Bentley's SAT catalogue, on the ConwayLife forum or on LifeWiki: a period-14 2c/7 glide-reflective ship and a period-8 c/2 ship in 3D5,7/6 (B6/S57), a period-4 c/4 ship in 3D2,5/5 (B5/S25), and a period-8 (0,1,1)c/2 ship in 3D5,8/5 (B5/S58). They were reported on the ConwayLife forum on 10 December 2026 (https://conwaylife.com/forums/viewtopic.php?t=7605). Patterns, rule ranges and smaller results (known gliders with tagalongs) are in `search/ships/` and `search/README.md`.

## 5. Limitations

- **Finite lattice.** All results are reported for a 40³ torus only.
- **Stochastic initial conditions.** The scripts do not fix a random seed, so the values in Section 4 are representative of individual runs rather than averages over a controlled ensemble.
- **Glider reconstruction.** The glider was reconstructed from the constraints stated in the text of Bays (1987), not from published coordinates.
- **Rule sweep.** The rule comparison in Section 4.3 was a qualitative assessment and is not included as a script in this repository.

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
python lifegame2d.py
python lifegame3d_explode.py
python lifegame3d_balanced.py
python lifegame3d_glider.py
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
├── lifegame2d.py            # 2D Game of Life (B3/S23)
├── lifegame3d_explode.py    # 3D, rule B3/S23
├── lifegame3d_balanced.py   # 3D, rule B5/S45 (Bays 4555)
├── lifegame3d_glider.py     # 3D, four Bays 4555 gliders
├── view3d.py                # Shared update and rendering code for 3D
├── search/                  # Spaceship and glider-gun search code, found ships (see search/README.md)
├── tests/                   # Tests (pytest; no GPU needed)
├── docs/                    # STATUS.md (current status) and RESEARCH_LOG.md (research notes, Japanese)
├── requirements.txt
├── CITATION.cff
└── LICENSE
```

## References

1. Gardner, M. (1970). Mathematical Games: The fantastic combinations of John Conway's new solitaire game "life". *Scientific American*, 223(4), 120–123.
2. Bays, C. (1987). Candidates for the Game of Life in Three Dimensions. *Complex Systems*, 1(3), 373–400.

## Acknowledgments

This project originated from the article "Part 1: Life Game" (Python + Pygame) in *Nikkei Software*, July 2019 issue, and extends it to three dimensions. The article's code is not included in this repository; the two-dimensional implementation was written independently.

## Citation

If you use this software, please cite it using the metadata in [`CITATION.cff`](./CITATION.cff).

## License

This project is released under the [MIT License](./LICENSE).
