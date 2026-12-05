"""Ricochet Robots game engine.

Pure game logic with no rendering dependencies: four coloured robots, four
matching targets, shared walls, colour selection, slide-until-obstacle
movement, the original's at-least-one-ricochet rule, move counting, undo
history, win detection, an exact shortest-solution solver and procedural
level generation.
"""

from __future__ import annotations

import random
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Set, Tuple


class Direction(Enum):
    """Cardinal directions the robot can be launched in."""

    UP = (0, -1)
    DOWN = (0, 1)
    LEFT = (-1, 0)
    RIGHT = (1, 0)

    @property
    def dx(self) -> int:
        return self.value[0]

    @property
    def dy(self) -> int:
        return self.value[1]

    @property
    def opposite(self) -> "Direction":
        return {
            Direction.UP: Direction.DOWN,
            Direction.DOWN: Direction.UP,
            Direction.LEFT: Direction.RIGHT,
            Direction.RIGHT: Direction.LEFT,
        }[self]



class RobotColor(Enum):
    """The four robot/target colors."""

    RED = (235, 80, 80)
    BLUE = (80, 140, 235)
    YELLOW = (240, 210, 80)
    GREEN = (120, 200, 120)

    @property
    def rgb(self) -> Tuple[int, int, int]:
        return self.value

    def darker(self, amount: int = 60) -> Tuple[int, int, int]:
        r, g, b = self.value
        return (max(0, r - amount), max(0, g - amount), max(0, b - amount))

    def lighter(self, amount: float = 0.35) -> Tuple[int, int, int]:
        """Blend the colour towards white by `amount` (0..1)."""
        r, g, b = self.value
        return (
            int(r + (255 - r) * amount),
            int(g + (255 - g) * amount),
            int(b + (255 - b) * amount),
        )

    @classmethod
    def all(cls) -> List["RobotColor"]:
        return [cls.RED, cls.BLUE, cls.YELLOW, cls.GREEN]


@dataclass(frozen=True)
class Cell:
    """An immutable grid coordinate."""

    x: int
    y: int

    def offset(self, dx: int, dy: int) -> "Cell":
        return Cell(self.x + dx, self.y + dy)


@dataclass(frozen=True)
class TargetChip:
    """One of the 17 target chips from the original game.

    ``color is None`` is the multicoloured vortex: any robot may reach it.
    """

    color: Optional[RobotColor]
    shape: str
    cell: Cell


@dataclass
class EngineMove:
    """A single move in a solution path."""

    color: RobotColor
    direction: Direction
    from_cell: Cell
    to_cell: Cell


@dataclass
class Level:
    """A single level definition."""

    name: str
    width: int
    height: int
    starts: Dict[RobotColor, Cell] = field(default_factory=dict)
    targets: Dict[RobotColor, Cell] = field(default_factory=dict)
    target_color: Optional[RobotColor] = None
    # Wall segments sit on the lattice between cells: (x, y, axis), where
    # axis 0 is the horizontal line above cell (x, y) and axis 1 the
    # vertical line left of cell (x, y).
    walls: Set[Tuple[int, int, int]] = field(default_factory=set)
    par: Optional[int] = None
    optimal: Optional[int] = None
    optimal_path: Optional[List[EngineMove]] = None
    # The classic 16x16 board carries all 17 chips; the current goal can be
    # any robot's target (the vortex), hence the separate goal cell.
    chips: List["TargetChip"] = field(default_factory=list)
    goal: Optional[Cell] = None

    def goal_cell(self) -> Optional[Cell]:
        if self.goal is not None:
            return self.goal
        if self.target_color is not None:
            return self.targets.get(self.target_color)
        return None


@dataclass
class MoveRecord:
    """A record of one robot launch for undo history."""

    color: RobotColor
    from_cell: Cell
    to_cell: Cell
    direction: Direction
    previous_direction: Optional[Direction] = None
    was_ricocheted: bool = False


# --------------------------------------------------------------------------- #
# Exact solver
# --------------------------------------------------------------------------- #

_DIR_STEPS = (
    (0, -1),  # up
    (0, 1),   # down
    (-1, 0),  # left
    (1, 0),   # right
)
_STEP_DIRECTION = (
    Direction.UP,
    Direction.DOWN,
    Direction.LEFT,
    Direction.RIGHT,
)


class _Solver:
    """Exact breadth-first solver over the joint robot state.

    States are stored as ``(target robot cell, sorted helper cells)``.  The
    three robots that are not the goal are interchangeable for the purpose of
    reaching the target - only their *positions* act as obstacles - so sorting
    them collapses equivalent states and shrinks the search space several
    times over.  Colours are restored when the path is converted back into
    moves that the engine can replay.

    Slides are expanded with precomputed rays (every cell ahead of a cell in
    each direction), which is roughly twenty times faster than the previous
    A* implementation while being exact.
    """

    def __init__(self, width: int, height: int, walls: Set[Cell]) -> None:
        self.width = width
        self.height = height
        rays: List[Tuple[Tuple[int, ...], ...]] = []
        for y in range(height):
            for x in range(width):
                here: List[Tuple[int, ...]] = []
                for dx, dy in _DIR_STEPS:
                    ray: List[int] = []
                    cx, cy = x, y
                    while True:
                        nx, ny = cx + dx, cy + dy
                        if not (0 <= nx < width and 0 <= ny < height):
                            break
                        if wall_between(walls, cx, cy, dx, dy):
                            break
                        ray.append(ny * width + nx)
                        cx, cy = nx, ny
                    here.append(tuple(ray))
                rays.append(tuple(here))
        self._rays = rays

    def _index(self, cell: Cell) -> int:
        return cell.y * self.width + cell.x

    def _cell(self, index: int) -> Cell:
        return Cell(index % self.width, index // self.width)

    def _slide(self, index: int, direction: int, occupied: Set[int]) -> int:
        destination = index
        for candidate in self._rays[index][direction]:
            if candidate in occupied:
                break
            destination = candidate
        return destination

    @staticmethod
    def _next_ricochet(last: int, direction: int) -> int:
        """Ricochet state: -1 none yet, 0..3 last direction, 4 ricocheted."""
        if last == 4:
            return 4
        if last == -1 or last == direction:
            return direction
        return 4

    def solve(
        self,
        robots: Dict[RobotColor, Cell],
        target_color: Optional[RobotColor],
        target_cell: Optional[Cell],
        max_nodes: int = 250_000,
        max_depth: Optional[int] = None,
    ) -> Optional[List[EngineMove]]:
        """Shortest move list from `robots`, or None if unsolved/too large.

        The target robot must ricochet at least once, as in the original
        rules.  `max_depth` prunes the search; a board whose solution is
        longer than the limit simply reports no path.  Used by the generator,
        which only needs boards that are neither trivial nor enormous.
        """
        if target_color is None or target_cell is None:
            return None
        if target_color not in robots:
            return None
        colors = [c for c in RobotColor.all() if c in robots]
        target_index = self._index(target_cell)
        goal = self._index(robots[target_color])
        # A robot already sitting on the target still has to move off and
        # return with a ricochet, so do not treat that as a 0-move solution.
        helpers = tuple(sorted(self._index(robots[c]) for c in colors if c != target_color))

        start = (goal, helpers, -1)
        seen = {start}
        queue = deque([(start, 0)])
        parent: Dict[tuple, tuple] = {}
        visited = 0

        while queue:
            state, depth = queue.popleft()
            visited += 1
            if visited > max_nodes:
                return None
            if max_depth is not None and depth >= max_depth:
                continue
            goal_cell, helpers, last = state
            occupied = set(helpers)
            occupied.add(goal_cell)

            for direction in range(4):
                destination = self._slide(goal_cell, direction, occupied)
                if destination == goal_cell:
                    continue
                new_last = self._next_ricochet(last, direction)
                successor = (destination, helpers, new_last)
                if successor not in seen:
                    seen.add(successor)
                    parent[successor] = (state, (goal_cell, destination, True))
                    if destination == target_index and new_last == 4:
                        return self._to_moves(parent, successor, robots, target_color)
                    queue.append((successor, depth + 1))

            for slot, helper in enumerate(helpers):
                occupied.discard(helper)
                for direction in range(4):
                    destination = self._slide(helper, direction, occupied)
                    if destination == helper:
                        continue
                    ordered = list(helpers)
                    ordered[slot] = destination
                    ordered.sort()
                    successor = (goal_cell, tuple(ordered), last)
                    if successor not in seen:
                        seen.add(successor)
                        parent[successor] = (state, (helper, destination, False))
                        queue.append((successor, depth + 1))
                occupied.add(helper)

        return None

    def solve_any(
        self,
        robots: Dict[RobotColor, Cell],
        target_cell: Cell,
        max_nodes: int = 300_000,
        max_depth: Optional[int] = None,
    ) -> Optional[List[EngineMove]]:
        """Shortest path for *any* robot to reach `target_cell` (vortex)."""
        best: Optional[List[EngineMove]] = None
        for color in (c for c in RobotColor.all() if c in robots):
            path = self.solve(
                robots,
                color,
                target_cell,
                max_nodes=max_nodes,
                max_depth=max_depth,
            )
            if path is not None and (best is None or len(path) < len(best)):
                best = path
        return best

    def reachable(
        self,
        robots: Dict[RobotColor, Cell],
        target_color: Optional[RobotColor],
        max_nodes: int = 120_000,
        max_depth: Optional[int] = None,
    ) -> Tuple[Dict[int, Tuple[int, tuple]], Dict[tuple, tuple]]:
        """Map every cell the goal robot can rest on to (moves, state).

        One breadth-first pass gives the shortest distance to *all* reachable
        cells, which lets the generator pick a far goal instead of solving
        once per candidate cell.
        """
        if target_color is None or target_color not in robots:
            return {}, {}
        colors = [c for c in RobotColor.all() if c in robots]
        goal = self._index(robots[target_color])
        helpers = tuple(sorted(self._index(robots[c]) for c in colors if c != target_color))
        start = (goal, helpers, -1)
        seen = {start}
        queue = deque([(start, 0)])
        parent = {}
        reached: Dict[int, Tuple[int, tuple]] = {goal: (0, start)}
        visited = 0

        while queue:
            state, depth = queue.popleft()
            visited += 1
            if visited > max_nodes:
                break
            if max_depth is not None and depth >= max_depth:
                continue
            goal_cell, helpers, last = state
            occupied = set(helpers)
            occupied.add(goal_cell)

            for direction in range(4):
                destination = self._slide(goal_cell, direction, occupied)
                if destination == goal_cell:
                    continue
                new_last = self._next_ricochet(last, direction)
                successor = (destination, helpers, new_last)
                if successor not in seen:
                    seen.add(successor)
                    parent[successor] = (state, (goal_cell, destination, True))
                    if new_last == 4:
                        reached.setdefault(destination, (depth + 1, successor))
                    queue.append((successor, depth + 1))

            for slot, helper in enumerate(helpers):
                occupied.discard(helper)
                for direction in range(4):
                    destination = self._slide(helper, direction, occupied)
                    if destination == helper:
                        continue
                    ordered = list(helpers)
                    ordered[slot] = destination
                    ordered.sort()
                    successor = (goal_cell, tuple(ordered), last)
                    if successor not in seen:
                        seen.add(successor)
                        parent[successor] = (state, (helper, destination, False))
                        queue.append((successor, depth + 1))
                occupied.add(helper)

        return reached, parent

    def _to_moves(
        self,
        parent: Dict[tuple, tuple],
        state: tuple,
        robots: Dict[RobotColor, Cell],
        target_color: RobotColor,
    ) -> Optional[List[EngineMove]]:
        """Rebuild the canonical path as concrete, colour-labelled moves."""
        steps: List[Tuple[int, int, bool]] = []
        cursor = state
        while cursor in parent:
            previous, step = parent[cursor]
            steps.append(step)
            cursor = previous
        steps.reverse()

        positions = {color: self._index(cell) for color, cell in robots.items()}
        moves: List[EngineMove] = []
        for source, destination, is_target in steps:
            if is_target:
                color = target_color
            else:
                color = next(
                    (c for c, at in positions.items() if at == source and c != target_color),
                    None,
                )
                if color is None:  # pragma: no cover - defensive
                    return None
            start, end = self._cell(source), self._cell(destination)
            if end.x != start.x:
                direction = Direction.RIGHT if end.x > start.x else Direction.LEFT
            elif end.y != start.y:
                direction = Direction.DOWN if end.y > start.y else Direction.UP
            else:  # pragma: no cover - defensive
                return None
            moves.append(EngineMove(color=color, direction=direction, from_cell=start, to_cell=end))
            positions[color] = destination
        return moves


class RicochetEngine:
    """Core game engine with four colored robots and an exact solver."""

    def __init__(self, level: Level) -> None:
        self.level = level
        self.robots: Dict[RobotColor, Cell] = dict(level.starts)
        self.active_color = next(iter(self.robots), RobotColor.RED)
        self.move_count = 0
        self.won = False
        self.history: List[MoveRecord] = []
        # The original rules require the target robot to change direction at
        # least once on its way to the chip.  Track each robot's last move
        # direction and whether it has ricocheted during the current round.
        self.last_direction: Dict[RobotColor, Direction] = {}
        self.ricocheted: Set[RobotColor] = set()

    # ------------------------------------------------------------------ #
    # Color selection
    # ------------------------------------------------------------------ #
    def select_color(self, color: RobotColor) -> None:
        if color in self.robots:
            self.active_color = color

    def active_robot(self) -> Cell:
        return self.robots[self.active_color]

    # ------------------------------------------------------------------ #
    # Query helpers
    # ------------------------------------------------------------------ #
    def is_within_bounds(self, cell: Cell) -> bool:
        return 0 <= cell.x < self.level.width and 0 <= cell.y < self.level.height

    def blocked(self, cell: Cell, direction: Direction) -> bool:
        """True if a wall segment stops a step from `cell` in `direction`."""
        return wall_between(
            self.level.walls, cell.x, cell.y, direction.dx, direction.dy
        )

    def occupied(self, cell: Cell) -> bool:
        return any(robot == cell for robot in self.robots.values())

    def can_move(self, color: RobotColor, direction: Direction) -> bool:
        robot = self.robots[color]
        next_cell = robot.offset(direction.dx, direction.dy)
        return (
            self.is_within_bounds(next_cell)
            and not self.occupied(next_cell)
            and not self.blocked(robot, direction)
        )

    # ------------------------------------------------------------------ #
    # Movement
    # ------------------------------------------------------------------ #
    def slide(self, color: RobotColor, direction: Direction) -> Cell:
        """Slide the given robot until it hits an obstacle. Does not mutate state."""
        current = self.robots[color]
        while True:
            candidate = current.offset(direction.dx, direction.dy)
            if not self.is_within_bounds(candidate):
                break
            if self.occupied(candidate):
                break
            if self.blocked(current, direction):
                break
            current = candidate
        return current

    @staticmethod
    def slide_from(
        pos: Cell,
        direction: Direction,
        walls: Set[Tuple[int, int, int]],
        other_robots: Set[Cell],
        width: int,
        height: int,
    ) -> Cell:
        """Slide from `pos` in `direction` given static obstacles. Pure helper."""
        current = pos
        while True:
            candidate = current.offset(direction.dx, direction.dy)
            if not (0 <= candidate.x < width and 0 <= candidate.y < height):
                break
            if wall_between(walls, current.x, current.y, direction.dx, direction.dy):
                break
            if candidate in other_robots:
                break
            current = candidate
        return current

    def launch(self, direction: Direction, color: Optional[RobotColor] = None) -> bool:
        if self.won:
            return False
        color = color if color is not None else self.active_color
        if color not in self.robots:
            return False
        robot = self.robots[color]
        if not self.can_move(color, direction):
            return False
        destination = self.slide(color, direction)
        if destination == robot:
            return False
        previous_direction = self.last_direction.get(color)
        self.history.append(
            MoveRecord(
                color=color,
                from_cell=robot,
                to_cell=destination,
                direction=direction,
                previous_direction=previous_direction,
                was_ricocheted=color in self.ricocheted,
            )
        )
        self.robots[color] = destination
        if previous_direction is not None and previous_direction != direction:
            self.ricocheted.add(color)
        self.last_direction[color] = direction
        self.move_count += 1
        self._check_win()
        return True

    def _check_win(self) -> None:
        goal = self.level.goal_cell()
        if goal is None:
            self.won = False
        elif self.level.target_color is None:
            self.won = any(
                cell == goal and color in self.ricocheted
                for color, cell in self.robots.items()
            )
        else:
            self.won = (
                self.robots.get(self.level.target_color) == goal
                and self.level.target_color in self.ricocheted
            )

    def on_target_without_ricochet(self) -> Optional[RobotColor]:
        """The robot sitting on the goal after a straight slide, if any.

        The original rules require the target robot to change direction at
        least once on its way to the chip.  Landing straight on the chip is
        not a win; the robot can move off and try another route.
        """
        goal = self.level.goal_cell()
        if goal is None:
            return None
        if self.level.target_color is None:
            candidates = [c for c, cell in self.robots.items() if cell == goal]
        else:
            color = self.level.target_color
            candidates = [color] if self.robots.get(color) == goal else []
        for color in candidates:
            if color not in self.ricocheted:
                return color
        return None

    # ------------------------------------------------------------------ #
    # Undo / reset
    # ------------------------------------------------------------------ #
    def undo(self) -> bool:
        if not self.history:
            return False
        record = self.history.pop()
        self.robots[record.color] = record.from_cell
        if record.previous_direction is None:
            self.last_direction.pop(record.color, None)
        else:
            self.last_direction[record.color] = record.previous_direction
        if record.was_ricocheted:
            self.ricocheted.add(record.color)
        else:
            self.ricocheted.discard(record.color)
        self.move_count = max(self.move_count - 1, 0)
        self._check_win()
        return True

    def reset(self) -> None:
        self.robots = dict(self.level.starts)
        self.move_count = 0
        self.won = False
        self.history.clear()
        self.last_direction.clear()
        self.ricocheted.clear()
        self.select_color(self.active_color)

    # ------------------------------------------------------------------ #
    # Solver
    # ------------------------------------------------------------------ #
    def compute_optimal(self, max_nodes: int = 300_000) -> Optional[int]:
        """Minimum number of moves to solve the level from its start state.

        The result (and the move sequence) is cached on the level, so loading
        the same level again is instant.  Returns None if the search limit is
        hit, which only happens on very open boards.
        """
        if self.level.optimal is not None and self.level.optimal_path is not None:
            return self.level.optimal
        goal = self.level.goal_cell()
        if goal is None:
            return None
        solver = _Solver(self.level.width, self.level.height, self.level.walls)
        if self.level.target_color is None:
            path = solver.solve_any(self.level.starts, goal, max_nodes=max_nodes)
        else:
            path = solver.solve(
                self.level.starts,
                self.level.target_color,
                goal,
                max_nodes=max_nodes,
            )
        if path is None:
            return None
        self.level.optimal = len(path)
        self.level.optimal_path = path
        return self.level.optimal

    def optimal_moves(self) -> Optional[int]:
        return self.compute_optimal()

    def optimal_path(self) -> Optional[List[EngineMove]]:
        """Optimal sequence from the level's start state."""
        if self.level.optimal_path is None:
            self.compute_optimal()
        return self.level.optimal_path

    def solve_current(self, max_nodes: int = 200_000) -> Optional[List[EngineMove]]:
        """Shortest sequence from the robots' *current* positions."""
        if self.won:
            return []
        goal = self.level.goal_cell()
        if goal is None:
            return None
        solver = _Solver(self.level.width, self.level.height, self.level.walls)
        if self.level.target_color is None:
            return solver.solve_any(self.robots, goal, max_nodes=max_nodes)
        return solver.solve(
            self.robots,
            self.level.target_color,
            goal,
            max_nodes=max_nodes,
        )

    def hint(self, max_nodes: int = 300_000) -> Optional[EngineMove]:
        """First move of a shortest solution from the current position."""
        path = self.solve_current(max_nodes=max_nodes)
        return path[0] if path else None

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #
    def is_solved(self) -> bool:
        return self.won

    def legal_moves(self, color: Optional[RobotColor] = None) -> List[Tuple[Direction, Cell]]:
        color = color if color is not None else self.active_color
        pos = self.robots[color]
        moves: List[Tuple[Direction, Cell]] = []
        for direction in Direction:
            destination = self.slide(color, direction)
            if destination != pos:
                moves.append((direction, destination))
        return moves

    def clone(self) -> "RicochetEngine":
        clone = RicochetEngine(self.level)
        clone.robots = dict(self.robots)
        clone.active_color = self.active_color
        clone.move_count = self.move_count
        clone.won = self.won
        clone.history = list(self.history)
        clone.last_direction = dict(self.last_direction)
        clone.ricocheted = set(self.ricocheted)
        return clone


# ---------------------------------------------------------------------- #
# Level data
# ---------------------------------------------------------------------- #


DIFFICULTIES = ["Classic", "Easy", "Medium", "Hard", "Insane"]
DIFFICULTY_GRID = {"Easy": (10, 10), "Medium": (14, 14), "Hard": (18, 18), "Insane": (22, 22)}
DIFFICULTY_WALL_DENSITY = {"Easy": 0.08, "Medium": 0.14, "Hard": 0.18, "Insane": 0.20}
DIFFICULTY_ROBOT_COUNT = {"Easy": 4, "Medium": 4, "Hard": 4, "Insane": 4}
DIFFICULTY_MIN_MOVES = {"Easy": 3, "Medium": 4, "Hard": 5, "Insane": 6}


def H(x: int, y: int, n: int = 1) -> Set[Tuple[int, int, int]]:
    """Horizontal wall segments on lattice line y, covering x .. x+n-1."""
    return {(x + i, y, 0) for i in range(n)}


def V(x: int, y: int, n: int = 1) -> Set[Tuple[int, int, int]]:
    """Vertical wall segments on lattice line x, covering y .. y+n-1."""
    return {(x, y + i, 1) for i in range(n)}


def WALLS(*parts: Set[Tuple[int, int, int]]) -> Set[Tuple[int, int, int]]:
    merged: Set[Tuple[int, int, int]] = set()
    for part in parts:
        merged |= part
    return merged


def wall_between(walls: Set[Tuple[int, int, int]], x: int, y: int, dx: int, dy: int) -> bool:
    """True if a wall segment blocks stepping from (x, y) by (dx, dy)."""
    if dx > 0:
        return (x + 1, y, 1) in walls
    if dx < 0:
        return (x, y, 1) in walls
    if dy > 0:
        return (x, y + 1, 0) in walls
    return (x, y, 0) in walls


def stoppable_cells(width: int, height: int, walls: Set[Tuple[int, int, int]]) -> List[Cell]:
    """Cells a robot can come to rest on: border cells or next to a wall."""
    out: List[Cell] = []
    for y in range(height):
        for x in range(width):
            if x == 0 or y == 0 or x == width - 1 or y == height - 1:
                out.append(Cell(x, y))
            elif (
                (x, y, 0) in walls
                or (x, y, 1) in walls
                or (x + 1, y, 1) in walls
                or (x, y + 1, 0) in walls
            ):
                out.append(Cell(x, y))
    return out


RC = RobotColor


def _level(
    name: str,
    w: int,
    h: int,
    starts: Dict[RC, Cell],
    targets: Dict[RC, Cell],
    target_color: RC,
    walls: Set[Tuple[int, int, int]],
    par: int,
) -> Level:
    return Level(
        name=name,
        width=w,
        height=h,
        starts=starts,
        targets=targets,
        target_color=target_color,
        walls=walls,
        par=par,
    )


# Goal per board (colour @ cell, optimal moves).  Keep new boards varied.
#   Easy   Tutorial    BLUE   @(5,3) opt 9
#   Easy   Crossroads  YELLOW @(1,6) opt 8
#   Easy   Box         GREEN  @(3,8) opt 9
#   Medium Tutorial    BLUE   @(9,11) opt 10
#   Medium Corner Trap YELLOW @(9,9) opt 10
#   Medium Maze        GREEN  @(13,8) opt 9
#   Hard   Gauntlet    BLUE   @(4,14) opt 11
#   Hard   Labyrinth   YELLOW @(13,7) opt 10
#   Hard   Spiral      GREEN  @(15,4) opt 11
#   Insane Gridlock    BLUE   @(4,2) opt 10
#   Insane Rat's Nest  YELLOW @(13,2) opt 10
#   Insane Far Side    GREEN  @(10,2) opt 10

def _corners(w: int, h: int) -> Dict[RC, Cell]:
    """Standard four starting corners used by the hand-built boards."""
    return {
        RC.RED: Cell(1, 1),
        RC.BLUE: Cell(w - 2, 1),
        RC.YELLOW: Cell(1, h - 2),
        RC.GREEN: Cell(w - 2, h - 2),
    }


def default_levels(difficulty: str = "Medium") -> List[Level]:
    """Hand-built boards.  Walls are lattice segments, not blocked cells."""
    if difficulty == "Classic":
        return [classic_level(seed=1)]

    if difficulty == "Easy":
        w, h = 10, 10
        return [
            _level(
                "Tutorial", w, h, _corners(w, h),
                {RC.RED: Cell(9, 2), RC.BLUE: Cell(5, 3), RC.YELLOW: Cell(3, 1), RC.GREEN: Cell(1, 4)},
                RC.BLUE,
                WALLS(H(2, 8, 2), H(3, 1, 3), H(3, 6, 2), H(6, 3, 3), V(1, 3, 2), V(8, 6, 2)),
                par=9,
            ),
            _level(
                "Crossroads", w, h, _corners(w, h),
                {RC.RED: Cell(5, 2), RC.BLUE: Cell(9, 8), RC.YELLOW: Cell(1, 6), RC.GREEN: Cell(7, 5)},
                RC.YELLOW,
                WALLS(H(1, 3, 2), H(1, 5, 1), H(3, 1, 2), H(3, 5, 6), H(3, 7, 3), H(5, 3, 3)),
                par=8,
            ),
            _level(
                "Box", w, h, _corners(w, h),
                {RC.RED: Cell(5, 2), RC.BLUE: Cell(0, 4), RC.YELLOW: Cell(5, 9), RC.GREEN: Cell(3, 8)},
                RC.GREEN,
                WALLS(H(2, 2, 6), H(2, 7, 6), V(2, 2, 6), V(7, 2, 6)),
                par=9,
            ),
        ]

    if difficulty == "Medium":
        w, h = 14, 14
        return [
            _level(
                "Tutorial", w, h, _corners(w, h),
                {RC.RED: Cell(11, 10), RC.BLUE: Cell(9, 11), RC.YELLOW: Cell(11, 3), RC.GREEN: Cell(8, 13)},
                RC.BLUE,
                WALLS(H(4, 1, 3), H(4, 12, 3), H(10, 4, 3), V(1, 4, 2), V(12, 10, 2)),
                par=10,
            ),
            _level(
                "Corner Trap", w, h, _corners(w, h),
                {RC.RED: Cell(0, 8), RC.BLUE: Cell(13, 7), RC.YELLOW: Cell(9, 9), RC.GREEN: Cell(0, 0)},
                RC.YELLOW,
                WALLS(H(1, 4, 2), H(2, 2, 2), H(4, 1, 3), H(4, 11, 3), H(10, 10, 2), H(11, 4, 2),
                    V(2, 2, 3), V(10, 10, 2)),
                par=10,
            ),
            _level(
                "Maze", w, h, _corners(w, h),
                {RC.RED: Cell(13, 5), RC.BLUE: Cell(2, 2), RC.YELLOW: Cell(11, 13), RC.GREEN: Cell(13, 8)},
                RC.GREEN,
                WALLS(H(1, 4, 2), H(2, 2, 2), H(4, 1, 3), H(4, 6, 2), H(4, 11, 3), H(6, 5, 2),
                    H(9, 8, 2), H(9, 9, 2), H(11, 4, 2), V(2, 2, 3), V(5, 3, 2), V(9, 8, 2),
                    V(10, 8, 2)),
                par=9,
            ),
        ]

    if difficulty == "Hard":
        w, h = 18, 18
        return [
            _level(
                "Gauntlet", w, h, _corners(w, h),
                {RC.RED: Cell(10, 9), RC.BLUE: Cell(4, 14), RC.YELLOW: Cell(10, 1), RC.GREEN: Cell(0, 0)},
                RC.BLUE,
                WALLS(H(1, 4, 2), H(1, 14, 2), H(2, 8, 2), H(4, 1, 10), H(4, 16, 10), H(6, 6, 6),
                    H(6, 10, 6), H(14, 8, 2), H(16, 4, 2), H(16, 14, 2)),
                par=11,
            ),
            _level(
                "Labyrinth", w, h, _corners(w, h),
                {RC.RED: Cell(10, 3), RC.BLUE: Cell(6, 7), RC.YELLOW: Cell(13, 7), RC.GREEN: Cell(17, 5)},
                RC.YELLOW,
                WALLS(H(1, 3, 2), H(1, 11, 2), H(2, 10, 2), H(3, 1, 12), H(3, 7, 12), H(3, 15, 11),
                    H(14, 10, 2), H(16, 3, 2), H(16, 11, 2), V(2, 10, 2), V(6, 1, 3), V(6, 13, 3),
                    V(11, 1, 3), V(11, 13, 3)),
                par=10,
            ),
            _level(
                "Spiral", w, h, _corners(w, h),
                {RC.RED: Cell(14, 6), RC.BLUE: Cell(11, 3), RC.YELLOW: Cell(12, 1), RC.GREEN: Cell(15, 4)},
                RC.GREEN,
                WALLS(H(2, 1, 14), H(2, 16, 14), H(3, 3, 12), H(3, 14, 12), H(4, 4, 11),
                    H(4, 13, 11), H(5, 5, 8), H(5, 12, 8), H(6, 6, 6), H(6, 11, 6), H(8, 8, 3),
                    H(8, 9, 3), V(1, 2, 14), V(4, 3, 2), V(4, 13, 2), V(5, 3, 3), V(5, 12, 3),
                    V(6, 3, 4), V(6, 11, 4), V(7, 3, 4), V(7, 11, 4), V(8, 3, 4), V(8, 8, 2),
                    V(8, 11, 4), V(9, 3, 4), V(9, 8, 2), V(9, 11, 4), V(10, 3, 4), V(10, 8, 2),
                    V(10, 11, 4), V(11, 3, 4), V(11, 11, 4), V(12, 3, 3), V(12, 12, 3),
                    V(13, 3, 2), V(13, 13, 2), V(14, 3, 12), V(16, 2, 14)),
                par=11,
            ),
        ]

    if difficulty == "Insane":
        w, h = 22, 22
        return [
            _level(
                "Gridlock", w, h, _corners(w, h),
                {RC.RED: Cell(13, 18), RC.BLUE: Cell(4, 2), RC.YELLOW: Cell(16, 12), RC.GREEN: Cell(21, 10)},
                RC.BLUE,
                WALLS(H(1, 4, 1), H(1, 6, 2), H(1, 11, 1), H(1, 17, 3), H(2, 2, 1), H(2, 10, 1),
                    H(2, 13, 1), H(2, 19, 1), H(3, 3, 2), H(3, 8, 1), H(4, 4, 2), H(4, 16, 2),
                    H(4, 20, 1), H(5, 2, 1), H(5, 12, 1), H(6, 5, 1), H(6, 14, 1), H(6, 19, 1),
                    H(7, 2, 1), H(7, 8, 1), H(7, 12, 1), H(7, 15, 1), H(7, 18, 1), H(7, 20, 1),
                    H(8, 1, 1), H(9, 19, 1), H(10, 1, 1), H(10, 11, 2), H(10, 14, 1), H(12, 8, 1),
                    H(13, 3, 2), H(13, 9, 1), H(14, 7, 2), H(14, 17, 1), H(15, 11, 2),
                    H(15, 16, 2), H(16, 9, 1), H(16, 13, 2), H(17, 2, 1), H(17, 10, 1),
                    H(17, 17, 1), H(18, 5, 1), H(18, 16, 1), H(19, 7, 1), H(19, 9, 1),
                    H(19, 13, 1), H(20, 3, 1), H(20, 5, 1), H(20, 8, 1), H(20, 14, 1),
                    H(20, 19, 1), V(4, 3, 2), V(5, 8, 2), V(10, 16, 3), V(11, 3, 3), V(13, 12, 2),
                    V(13, 18, 2), V(14, 2, 2), V(15, 11, 2), V(16, 4, 2), V(16, 13, 2)),
                par=10,
            ),
            _level(
                "Rat's Nest", w, h, _corners(w, h),
                {RC.RED: Cell(11, 11), RC.BLUE: Cell(3, 3), RC.YELLOW: Cell(13, 2), RC.GREEN: Cell(21, 4)},
                RC.YELLOW,
                WALLS(H(1, 4, 1), H(1, 9, 3), H(3, 2, 1), H(3, 4, 1), H(3, 19, 1), H(4, 11, 1),
                    H(4, 13, 2), H(4, 16, 1), H(4, 18, 2), H(5, 6, 1), H(6, 5, 1), H(6, 14, 1),
                    H(6, 20, 1), H(7, 6, 2), H(7, 19, 1), H(8, 3, 2), H(8, 7, 2), H(8, 11, 1),
                    H(8, 18, 1), H(9, 12, 1), H(10, 2, 1), H(10, 9, 1), H(10, 14, 1), H(10, 19, 2),
                    H(11, 4, 1), H(11, 6, 1), H(11, 11, 1), H(12, 2, 2), H(12, 15, 1),
                    H(12, 18, 1), H(13, 17, 1), H(14, 13, 1), H(14, 16, 1), H(15, 8, 1),
                    H(15, 17, 2), H(15, 19, 1), H(16, 3, 1), H(16, 5, 1), H(16, 10, 1),
                    H(16, 13, 1), H(17, 4, 1), H(17, 8, 1), H(17, 16, 1), H(18, 1, 1),
                    H(19, 19, 2), H(20, 7, 1), H(20, 13, 1), V(2, 17, 2), V(5, 18, 2), V(6, 1, 3),
                    V(7, 9, 2), V(8, 6, 2), V(8, 14, 2), V(9, 3, 3), V(14, 3, 2), V(17, 11, 2),
                    V(19, 9, 4), V(19, 17, 3)),
                par=10,
            ),
            _level(
                "Far Side", w, h, _corners(w, h),
                {RC.RED: Cell(0, 10), RC.BLUE: Cell(3, 1), RC.YELLOW: Cell(10, 16), RC.GREEN: Cell(10, 2)},
                RC.GREEN,
                WALLS(H(1, 6, 1), H(1, 10, 2), H(2, 1, 2), H(2, 2, 2), H(2, 5, 2), H(2, 18, 1),
                    H(3, 3, 2), H(3, 7, 1), H(3, 20, 1), H(4, 17, 1), H(5, 12, 1), H(5, 19, 1),
                    H(6, 5, 1), H(6, 7, 1), H(7, 3, 1), H(7, 6, 1), H(7, 16, 1), H(7, 18, 1),
                    H(8, 8, 1), H(8, 11, 1), H(8, 14, 1), H(8, 20, 2), H(9, 19, 2), H(10, 2, 1),
                    H(10, 7, 1), H(10, 9, 2), H(10, 11, 1), H(10, 14, 1), H(10, 17, 3),
                    H(11, 4, 1), H(11, 18, 2), H(12, 13, 1), H(13, 8, 1), H(14, 5, 1), H(15, 4, 1),
                    H(15, 6, 1), H(15, 11, 1), H(16, 9, 1), H(16, 16, 1), H(17, 1, 2),
                    H(17, 12, 4), H(17, 14, 2), H(19, 4, 1), H(19, 7, 2), H(19, 18, 1),
                    H(19, 20, 1), H(20, 2, 1), H(20, 5, 1), V(2, 1, 2), V(2, 9, 2), V(3, 1, 3),
                    V(6, 10, 2), V(9, 19, 2), V(11, 17, 2), V(12, 5, 2), V(12, 17, 2), V(14, 2, 2),
                    V(16, 19, 2), V(17, 11, 2), V(17, 17, 2), V(18, 5, 2), V(18, 14, 2)),
                par=10,
            ),
        ]


def load_level(name: str, difficulty: str = "Medium") -> Optional[Level]:
    for level in default_levels(difficulty):
        if level.name == name:
            return level
    return None


# ---------------------------------------------------------------------- #
# Classic board
# ---------------------------------------------------------------------- #

_COLOR_BY_NAME = {
    "red": RobotColor.RED,
    "blue": RobotColor.BLUE,
    "yellow": RobotColor.YELLOW,
    "green": RobotColor.GREEN,
}


def _classic_board():
    """Walls and all 17 chips of the original 16x16 board.

    The four 8x8 quadrants use the classic A1/B1/C1/D1 tile sides.  Each
    quadrant is rotated into place; the four centre squares are sealed by
    the centrepiece.
    """
    walls: Set[Tuple[int, int, int]] = set()
    chips: List[TargetChip] = []

    def v(x: int, y: int) -> None:
        walls.add((x, y, 1))

    def h(x: int, y: int) -> None:
        walls.add((x, y, 0))

    def add_chip(color: str, shape: str, x: int, y: int) -> None:
        chips.append(TargetChip(_COLOR_BY_NAME.get(color), shape, Cell(x, y)))

    # Upper-left quadrant (A1).
    for r, c in ((0, 1), (1, 3), (2, 1), (3, 6), (6, 2)):
        v(c + 1, r)
    for r, c in ((0, 4), (1, 1), (3, 6), (5, 0), (6, 3)):
        h(c, r + 1)
    for r, c, color, shape in (
        (1, 4, "red", "circle"),
        (2, 1, "green", "triangle"),
        (3, 6, "yellow", "hex"),
        (6, 3, "blue", "square"),
    ):
        add_chip(color, shape, c, r)

    # Upper-right quadrant (B1), rotated 90 degrees.
    for r, c in ((0, 4), (1, 1), (3, 5), (5, 4), (6, 1)):
        h(15 - r, c + 1)
    for r, c in ((0, 2), (3, 6), (4, 0), (4, 4), (6, 1)):
        v(15 - r, c)
    for r, c, color, shape in (
        (1, 2, "yellow", "circle"),
        (3, 6, "blue", "triangle"),
        (5, 4, "red", "square"),
        (6, 1, "green", "hex"),
    ):
        add_chip(color, shape, 15 - r, c)

    # Lower-right quadrant (C1), rotated 180 degrees.
    for r, c in ((0, 3), (1, 5), (3, 1), (4, 4), (5, 2), (5, 7)):
        v(15 - c, 15 - r)
    for r, c in ((1, 6), (2, 1), (3, 5), (5, 2), (5, 7), (6, 0)):
        h(15 - c, 15 - r)
    for r, c, color, shape in (
        (1, 6, "blue", "circle"),
        (3, 1, "yellow", "triangle"),
        (4, 5, "green", "square"),
        (5, 2, "red", "hex"),
        (5, 7, "vortex", "vortex"),
    ):
        add_chip(color, shape, 15 - c, 15 - r)

    # Lower-left quadrant (D1), rotated 270 degrees.
    for r, c in ((0, 3), (1, 0), (2, 6), (4, 2), (5, 6)):
        h(r, 15 - c)
    for r, c in ((1, 1), (1, 6), (4, 2), (4, 7), (5, 0)):
        v(r + 1, 15 - c)
    for r, c, color, shape in (
        (1, 1, "red", "triangle"),
        (2, 6, "green", "circle"),
        (4, 2, "blue", "hex"),
        (5, 7, "yellow", "square"),
    ):
        add_chip(color, shape, r, 15 - c)

    # The centrepiece seals the middle 2x2 squares.
    for i in (6, 8):
        for j in (7, 8):
            h(j, i + 1)
            v(i + 1, j)

    return walls, chips


def classic_level(seed: Optional[int] = None) -> Level:
    """The original 16x16 board with four robots and all 17 chips."""
    walls, chips = _classic_board()
    blocked = {chip.cell for chip in chips}
    blocked |= {Cell(7, 7), Cell(8, 7), Cell(7, 8), Cell(8, 8)}
    free = [
        Cell(x, y)
        for y in range(16)
        for x in range(16)
        if Cell(x, y) not in blocked
    ]
    # The original rules start the robots on random target-free squares.
    random.Random(seed).shuffle(free)
    starts = {
        color: free[index]
        for index, color in enumerate(
            (RobotColor.RED, RobotColor.BLUE, RobotColor.YELLOW, RobotColor.GREEN)
        )
    }
    return Level(
        name="Classic Board",
        width=16,
        height=16,
        starts=starts,
        targets={},
        target_color=None,
        walls=walls,
        chips=chips,
    )


# ---------------------------------------------------------------------- #
# Procedural generation
# ---------------------------------------------------------------------- #
def _free_cells(width: int, height: int) -> List[Cell]:
    """Every cell of the board; wall segments live between cells."""
    return [Cell(x, y) for y in range(height) for x in range(width)]


def generate_level(
    difficulty: str = "Medium",
    seed: Optional[int] = None,
    target_color: Optional[RobotColor] = None,
    time_budget: float = 0.7,
    avoid_color: Optional[RobotColor] = None,
) -> Level:
    """Procedurally generate a solvable, non-trivial Ricochet Robots level.

    Difficulty controls the grid size, wall density, number of robots and the
    minimum length of the shortest solution.  Candidate boards are verified
    with the exact solver, so a generated level always has a real solution;
    the longest board found is returned if no candidate reaches the minimum
    within the time budget.
    """
    if difficulty not in DIFFICULTY_GRID:
        difficulty = "Medium"
    width, height = DIFFICULTY_GRID[difficulty]
    density = DIFFICULTY_WALL_DENSITY[difficulty]
    colors = RobotColor.all()[: DIFFICULTY_ROBOT_COUNT[difficulty]]
    min_moves = DIFFICULTY_MIN_MOVES[difficulty]

    rng = random.Random(seed)
    pool = [c for c in colors if c != avoid_color] or colors
    tc = target_color if target_color in colors else rng.choice(pool)
    corners = [
        Cell(1, 1),
        Cell(width - 2, 1),
        Cell(1, height - 2),
        Cell(width - 2, height - 2),
    ]
    starts = {color: corners[i] for i, color in enumerate(colors)}
    start_cells = set(starts.values())

    deadline = time.monotonic() + time_budget
    best: Optional[Level] = None
    best_path: Optional[List[EngineMove]] = None

    for attempt in range(120):
        if time.monotonic() > deadline:
            break

        # --- walls: short straight segments on the lattice ---
        walls: Set[Tuple[int, int, int]] = set()
        runs = max(5, int((width + height) * density * 1.4))
        for _ in range(runs):
            length = rng.randint(2, 4)
            if rng.random() < 0.5:
                x = rng.randint(0, width - length)
                y = rng.randint(1, height - 1)
                walls |= {(x + i, y, 0) for i in range(length)}
            else:
                x = rng.randint(1, width - 1)
                y = rng.randint(0, height - length)
                walls |= {(x, y + i, 1) for i in range(length)}

        free = [c for c in _free_cells(width, height) if c not in start_cells]
        if len(free) < len(colors) + 4:
            continue

        solver = _Solver(width, height, walls)
        reached, parent = solver.reachable(
            starts, tc, max_nodes=120_000, max_depth=min_moves + 8
        )
        if not reached:
            continue

        usable = [
            (depth, index)
            for index, (depth, _state) in reached.items()
            if solver._cell(index) not in start_cells
        ]
        if not usable:
            continue
        far = [item for item in usable if item[0] >= min_moves]
        depth, index = rng.choice(far or usable)

        goal_cell = solver._cell(index)
        path = solver._to_moves(parent, reached[index][1], starts, tc)
        if not path:
            continue

        others = [c for c in colors if c != tc]
        spots = [
            c
            for c in stoppable_cells(width, height, walls)
            if c != goal_cell and c not in start_cells
        ]
        if len(spots) < len(others):
            spots = [c for c in free if c != goal_cell]
        targets: Dict[RobotColor, Cell] = {tc: goal_cell}
        for color, cell in zip(others, rng.sample(spots, len(others))):
            targets[color] = cell

        level = Level(
            name=f"Random Board #{seed}" if seed is not None else "Random Board",
            width=width,
            height=height,
            starts=dict(starts),
            targets=targets,
            target_color=tc,
            walls=walls,
        )

        if best_path is None or len(path) > len(best_path):
            best, best_path = level, path
        if depth >= min_moves:
            level.optimal = len(path)
            level.optimal_path = path
            return level

    if best is not None:
        best.optimal = len(best_path) if best_path else None
        best.optimal_path = best_path
        return best

    # Fallback: an empty board is always solvable, so pick a far goal cell.
    spots = [c for c in stoppable_cells(width, height, set()) if c not in starts.values()]
    far = [
        c for c in spots
        if abs(c.x - starts[tc].x) + abs(c.y - starts[tc].y) >= max(4, width // 3)
    ]
    goal_cell = rng.choice(far or spots)
    picks = [c for c in spots if c != goal_cell]
    rng.shuffle(picks)
    targets: Dict[RobotColor, Cell] = {tc: goal_cell}
    for color in colors:
        if color != tc:
            targets[color] = picks.pop()
    empty = Level(
        name="Open Board",
        width=width,
        height=height,
        starts=dict(starts),
        targets=targets,
        target_color=tc,
        walls=set(),
    )
    empty.optimal_path = _Solver(width, height, set()).solve(
        empty.starts, tc, empty.targets[tc], max_nodes=80_000
    )
    empty.optimal = len(empty.optimal_path) if empty.optimal_path is not None else None
    return empty
