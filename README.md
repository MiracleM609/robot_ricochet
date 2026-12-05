# Ricochet Robots

A pygame clone of the classic sliding-robot board game. Four robots share a board
with walls. Robots never steer — you launch one in a direction and it slides until
a wall, another robot, or the board edge stops it. Get the goal robot onto its
matching target in as few moves as possible, and make it ricochet at least once on
the way, as the original rules require.

![Ricochet Robots preview](preview_medium.png)

## Requirements

- Python 3.9 or newer
- [pygame](https://www.pygame.org/) 2.x

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install pygame
```

## Run

```bash
python3 game.py
```

The game opens in **Classic** mode: the original 16×16 board with its sealed
centre, all four robots, and a shuffled deck of the 17 target chips (including
the multicoloured vortex, which any robot may collect).

## How to play

1. Pick a robot — click it on the board, click its card in the side panel, or
   press `1`–`4`.
2. Launch it with an arrow key, or by clicking a square in the same row or column:
   the robot slides that way until something stops it.
3. Move robots around each other to build walls out of robots. Using the other
   three robots as obstacles is the heart of the game.
4. Land the goal robot on its chip **with at least one ricochet** — it must change
   direction at least once during the round. Landing straight on the chip does not
   count; move it off and come back another way.

The side panel shows the current chip or target, the move count, and the optimal
move count for the board, so you can see how far off your solution was.

## Controls

| Input | Action |
| --- | --- |
| Arrow keys | Slide the selected robot |
| Click robot / `1`–`4` | Select a robot |
| Click a square in line with the robot | Slide it toward that square |
| `Z` / Undo | Undo the last move |
| `R` / Reset | Reset the board (in Classic, retry the current chip) |
| `H` / Hint | Show the first move of a shortest solution |
| `S` / Solution | Play back a full shortest solution |
| `G` / New game | New random board (Classic: new shuffled game) |
| `N` / Next | Next chip (Classic) or next board |
| `P` / Previous | Previous board (practice modes) |
| `Q` or `Esc` | Quit |

## Modes

**Classic** follows the original game: collect all 17 chips one at a time on the
16×16 board, keeping every robot where it landed for the next chip. Chips already
covered by a robot are skipped so no round starts solved.

**Practice boards** come in four difficulties, each with three hand-built boards
and endless procedurally generated ones (`G`):

| Difficulty | Grid | Walls | Minimum optimal solution |
| --- | --- | --- | --- |
| Easy | 10×10 | sparse | 3 moves |
| Medium | 14×14 | moderate | 4 moves |
| Hard | 18×18 | dense | 5 moves |
| Insane | 22×22 | dense | 6 moves |

In practice modes you solve a single target, and the panel shows the optimal number
of moves for comparison.

## Project layout

| File | Purpose |
| --- | --- |
| `game.py` | pygame front end: board and panel rendering, animations, input, classic game flow |
| `engine.py` | Pure game logic: rules, ricochet tracking, undo, exact breadth-first solver, level data and generation |
| `check_walls.py` | Pixel-level render check; also saves the preview PNGs |

`engine.py` has no rendering dependency, so the rules and solver can be used or
tested on their own.

## Solver

`engine.py` contains an exact breadth-first solver over joint robot states. The
three robots that are not the goal are interchangeable for the purpose of reaching
the target — only their positions matter as obstacles — so their cells are sorted,
which collapses equivalent states and keeps the search small enough to run
instantly on the built-in boards. It powers the Hint button, the Optimal counter,
solution playback, and the generator, which only returns boards the solver has
verified to have a real solution of at least the difficulty's minimum length.

## Render checks

`check_walls.py` renders every built-in board plus one generated board per
difficulty offscreen (SDL dummy driver) and asserts, pixel by pixel, that:

- every wall segment is drawn as a thin line on the cell lattice,
- no cell interior is filled with wall colour,
- lattice lines without a wall, including the borders, stay clear,
- target chips and robot sprites stay inside their cells,
- the goal highlight paints only inside the goal cell.

It also writes `preview_easy.png`, `preview_medium.png`, `preview_insane.png` and
`preview_classic.png`, then reloads those files and runs the same assertions on
them. It exits non-zero and prints per-board detail on any failure.

```bash
python3 check_walls.py
```

This was created using Freebuff
If you want to make your own AI Stuff for free: https://freebuff.com/?ref=ref-e47f019b-116f-4c79-a572-cbd90ad5cab0&via=rewards_link 

