# Life Game 3D

[![README-English](https://img.shields.io/badge/README-English-blue?style=flat-square)](./README.md)
[![README-日本語](https://img.shields.io/badge/README-日本語-blue?style=flat-square)](./README.ja.md)

[![License: MIT](https://img.shields.io/github/license/y177649/life-game-3d?style=flat-square)](./LICENSE)
[![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)](#)
[![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white)](#)
[![Pygame](https://img.shields.io/badge/Pygame-2E7D32?style=flat-square)](#)

<div align="center">

| Same rule as 2D (explodes) | Rule tuned for 3D (balanced) | 3D gliders |
|---|---|---|
| ![explode](screenshot_explode.png) | ![balanced](screenshot_balanced.png) | ![glider](screenshot_glider.png) |

**What happens when Conway's Game of Life goes 3D?**
<br>
An experiment that extends the Game of Life to a 40×40×40 grid, written in Python + NumPy + Pygame.

</div>

## Contents

| File | What it shows |
|---|---|
| `lifegame2d.py` | The classic 2D Game of Life (B3/S23). Draw cells with the mouse |
| `lifegame3d_explode.py` | 3D with **the same rule as 2D** → the population explodes |
| `lifegame3d_balanced.py` | 3D with **a rule tuned for 3D** (Bays 4555) → grows, then settles down |
| `lifegame3d_glider.py` | Four **3D gliders** of Bays 4555 flying through space |
| `view3d.py` | Shared simulation and rendering code for the 3D versions |

The 3D scripts differ only in their rule and how they place the initial seed.

## Quick Start

```
git clone https://github.com/y177649/life-game-3d.git
cd life-game-3d
pip install -r requirements.txt

python lifegame2d.py
python lifegame3d_explode.py
python lifegame3d_balanced.py
python lifegame3d_glider.py
```

On Windows, use `py` instead of `python` if `python` is not on your PATH.

## Controls

| Key / mouse | 2D | 3D |
|---|---|---|
| `Space` | Start / pause | Start / pause (starts running on launch) |
| `N` | Step one generation (while paused) | – |
| `R` | Random pattern | Re-seed |
| `C` | Clear | – |
| `+` / `-` | Speed up / slow down | – |
| Left drag | Draw cells | Rotate the view |
| Right drag | Erase cells | – |
| Arrow keys | – | Rotate the view |
| `Esc` | Quit | Quit |

## Background

### The Game of Life in 2D

A cellular automaton devised by mathematician John Horton Conway in 1970. Each cell is either alive or dead, and its next state depends on how many of its 8 neighbors are alive.

| Current state | Live neighbors | Next generation |
|---|---|---|
| Dead | exactly 3 | Born |
| Alive | 2 or 3 | Survives |
| Alive | any other number | Dies (loneliness / overcrowding) |

This rule is written **B3/S23** (Birth 3 / Survive 2, 3). From such a simple rule you get still lifes, oscillators and moving patterns (gliders), and a random soup **neither grows forever nor dies out at once**.

### 2D rule in 3D: the population explodes

In 3D each cell has **26 neighbors instead of 8**. B3/S23 was tuned for 8 neighbors, so with 26 the condition "3 neighbors → birth" is met far too easily. In `lifegame3d_explode.py`, a small seed in the center (12³ at 30% density) swells to roughly 10,000 cells within a few dozen generations and keeps churning chaotically.

### A rule that works in 3D: Bays 4555

**Carter Bays** searched for 3D rules that behave like the Game of Life in *"Candidates for the Game of Life in Three Dimensions"* (Complex Systems, 1987). He defined "Life-like" roughly as:

1. Starting from a random seed, the population does not grow without bound
2. Gliders (moving patterns) exist and arise naturally from random seeds

He proposed **4555 (S4-5 / B5)** and **5766 (S5-7 / B6)** as rules that satisfy these conditions. `lifegame3d_balanced.py` uses 4555 = **B5/S45**.

Seeding the whole grid at 20% density typically gives (varies with the random seed):

| Generation | Live cells |
|---|---|
| 1 | ~14,700 |
| 25 | ~5,500 |
| 50 | ~1,100 |
| 75 | ~170 |
| 100+ | ~65 (oscillators remain) |

The population surges into chaos, then shrinks until a few still lifes and oscillators are left — the same arc as a random soup in the 2D Game of Life.

#### Other rules I tried

I brute-forced combinations of birth and survival counts on the 40³ grid. Most rules either froze quickly or kept churning while filling 20–30% of the grid. For example, B5/S2-4, B5/S3-5 and B6-7/S2-4 keep writhing; B6/S2-4 and B8-9/S3-6 freeze within a few dozen generations. 4555 was the most Life-like in the sense of "boom, then settle".

### 3D gliders

Figure 8 of Bays' paper shows the 4555 glider. The text states that it:

- consists of **10 cells**
- has **period 4** (returns to its shape every 4 generations)
- by then has moved **one cell along each of two axes and not at all along the third** (diagonally at 45°), so it has 12 possible directions

The figure is a 3D drawing, so reading exact coordinates from it is hard. Instead I brute-forced configurations matching those conditions (10 cells, period 4, one-cell move along two axes) plus what the figure shows (two cells thick, mirror-symmetric). The search found one glider: 4 phases × 4 orientations.

```
x=0      x=1      x=2      x=3        (cross-sections: y vertical, z horizontal)
##.      ..#      ..#      ##.
...      ##.      ##.      ...
```

`lifegame3d_glider.py` places four of them, re-oriented by swapping and flipping axes. On the 40³ torus each glider returns to its start after 160 generations, and the positions are chosen so they do not collide within 1,000 generations.

Gliders rarely emerge from random seeds. I ran 30 trials of 300 generations from random seeds on the 40³ grid and 20,000 trials of 40 generations from small seeds (3–4 cells across); not a single glider appeared naturally. Bays' own tally also reports only one observed glider.

## How It Works

- **Grid**: a NumPy array (64,000 cells in 3D)
- **Counting neighbors**: shifting by ±1 along each axis with `np.roll` and summing gives the 3×3×3 box sum; subtracting the cell itself leaves the number of live neighbors. That is 6 shifts instead of 26. The 2D version computes the 3×3 sum the same way
- **Updating**: the current grid is read-only and the result is written to a new array, so all cells update simultaneously
- **Edges**: both 2D and 3D wrap around as a torus — a cell leaving one edge enters from the opposite edge
  - Conway's and Bays' definitions assume an **infinite** grid, so some approximation is unavoidable
  - With "outside is always dead", edge cells have fewer neighbors (2D: 8 inside / 5 on edges / 3 at corners; 3D: 26 / 17 on faces / 11 on edges / 7 at corners). The border becomes a different world and gliders break apart on the walls
  - On a torus every cell sees the same conditions, and gliders keep flying until they hit something (once around the 40-cell grid in 160 generations)
  - Both methods give identical results while activity stays at least 2 cells from the edge
- **Rendering**: custom rotation and perspective projection, drawing squares from back to front (painter's algorithm). Interior cells whose six faces are all covered are skipped

## References

- Carter Bays, "Candidates for the Game of Life in Three Dimensions", *Complex Systems* 1 (1987)
- This project started from the article series "Part 1: Life Game" (Python + Pygame) in *Nikkei Software*, July 2019, and extends it to 3D. The article's code is not included in this repository; the 2D version here was written from scratch.

## Contact

- Bug reports / requests: [Issues](https://github.com/y177649/life-game-3d/issues)

## License

[MIT License](./LICENSE)
