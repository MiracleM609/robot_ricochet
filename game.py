"""Ricochet Robots - a pygame clone of the classic sliding-robot board game.

Four robots share a board.  Robots never steer: once launched they slide until
a wall, another robot or the board edge stops them.  Land the goal robot on its
matching target in as few moves as possible, and make it ricochet at least once
on the way, as the original rules require.

The default Classic mode follows the original: the 16x16 board with its sealed
centre, all four robots, and a shuffled deck of the 17 target chips (including
the multicoloured vortex).  The smaller practice boards remain available from
the difficulty row.

Run with:  python3 game.py
"""

from __future__ import annotations

import math
import random
import sys
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import pygame

from engine import (
    DIFFICULTIES,
    Cell,
    Direction,
    EngineMove,
    Level,
    RicochetEngine,
    RobotColor,
    TargetChip,
    classic_level,
    default_levels,
    generate_level,
)

# --------------------------------------------------------------------------- #
# Theme
# --------------------------------------------------------------------------- #
FPS = 60

PANEL_W = 384
PANEL_PAD = 26
BOARD_MARGIN = 22
WINDOW_H = 780

MAX_CELL = 58
MIN_CELL = 20
BOARD_MAX_W = 780
BOARD_MAX_H = 700

BG_TOP = (20, 23, 30)
BG_BOTTOM = (11, 13, 18)
PANEL_TOP = (31, 35, 44)
PANEL_BOTTOM = (23, 26, 33)
CARD = (40, 45, 57)
CARD_HOVER = (48, 54, 68)
CARD_BORDER = (57, 64, 79)
DIVIDER = (49, 55, 68)
TEXT = (238, 241, 247)
TEXT_DIM = (160, 168, 184)
TEXT_MUTED = (113, 121, 138)
ACCENT = (122, 193, 255)
SUCCESS = (124, 213, 145)
WARNING = (247, 189, 108)

BOARD_BASE = (234, 231, 224)
BOARD_TINT = (228, 225, 218)
BOARD_FRAME = (55, 61, 74)
BOARD_SHADOW = (8, 10, 14)
CELL_LINE = (212, 207, 196)
WALL = (32, 35, 41)
TOKEN_INK = (20, 22, 26)
TARGET_SHAPES = {
    RobotColor.RED: "circle",
    RobotColor.BLUE: "square",
    RobotColor.YELLOW: "hex",
    RobotColor.GREEN: "triangle",
}

FONT_FAMILY = "helveticaneue,arial"


def blend(a: Tuple[int, int, int], b: Tuple[int, int, int], t: float) -> Tuple[int, int, int]:
    """Mix colour a towards colour b by t (0..1)."""
    t = max(0.0, min(1.0, t))
    return (
        int(a[0] + (b[0] - a[0]) * t),
        int(a[1] + (b[1] - a[1]) * t),
        int(a[2] + (b[2] - a[2]) * t),
    )


class Fonts:
    """Cached system fonts, with a fallback chain that works cross-platform."""

    def __init__(self) -> None:
        self._cache: Dict[Tuple[int, bool], pygame.font.Font] = {}

    def get(self, size: int, bold: bool = False) -> pygame.font.Font:
        key = (size, bold)
        if key not in self._cache:
            self._cache[key] = pygame.font.SysFont(FONT_FAMILY, size, bold=bold)
        return self._cache[key]


def draw_text(
    surface: pygame.Surface,
    text: str,
    font: pygame.font.Font,
    colour: Tuple[int, int, int],
    x: float,
    y: float,
    anchor: str = "topleft",
) -> pygame.Rect:
    image = font.render(text, True, colour)
    rect = image.get_rect(**{anchor: (int(x), int(y))})
    surface.blit(image, rect)
    return rect


def wrap_text(
    text: str,
    font: pygame.font.Font,
    width: int,
    max_lines: int = 2,
) -> List[str]:
    """Split text into at most max_lines lines that fit the given width."""
    words = text.split()
    lines: List[str] = []
    while words and len(lines) < max_lines:
        line = words.pop(0)
        while words:
            candidate = f"{line} {words[0]}"
            if font.size(candidate)[0] <= width:
                line = candidate
                words.pop(0)
            else:
                break
        lines.append(line)
    if words:
        # Messages used here fit in two lines; keep any remainder visible
        # rather than silently dropping it if that ever changes.
        lines[-1] = f"{lines[-1]} {' '.join(words)}"
    return lines


def draw_dashed_line(
    surface: pygame.Surface,
    colour: Tuple[int, int, int],
    start: Tuple[float, float],
    end: Tuple[float, float],
    width: int = 2,
    dash: int = 9,
    gap: int = 7,
) -> None:
    dx, dy = end[0] - start[0], end[1] - start[1]
    length = math.hypot(dx, dy)
    if length < 1:
        return
    ux, uy = dx / length, dy / length
    travelled = 0.0
    while travelled < length:
        head = travelled + dash
        a = (start[0] + ux * travelled, start[1] + uy * travelled)
        b = (start[0] + ux * min(head, length), start[1] + uy * min(head, length))
        pygame.draw.line(surface, colour, a, b, width)
        travelled += dash + gap


def _polygon(
    centre: Tuple[int, int], radius: float, sides: int, rotation: float = -math.pi / 2
) -> List[Tuple[int, int]]:
    cx, cy = centre
    return [
        (
            int(round(cx + math.cos(rotation + i * 2 * math.pi / sides) * radius)),
            int(round(cy + math.sin(rotation + i * 2 * math.pi / sides) * radius)),
        )
        for i in range(sides)
    ]


def draw_chip_symbol(
    surface: pygame.Surface,
    shape: str,
    centre: Tuple[int, int],
    radius: float,
    colour: Tuple[int, int, int] = TOKEN_INK,
) -> None:
    """The four printed symbols used by the original target chips."""
    width = max(2, int(round(radius * 0.3)))
    cx, cy = centre
    if shape == "circle":
        pygame.draw.circle(surface, colour, centre, int(radius), width=width)
        pygame.draw.circle(surface, colour, centre, max(1, int(radius * 0.22)))
    elif shape == "triangle":
        pygame.draw.polygon(surface, colour, _polygon(centre, radius, 3), width=width)
    elif shape == "square":
        side = int(radius * 1.5)
        pygame.draw.rect(
            surface, colour, (cx - side // 2, cy - side // 2, side, side), width=width
        )
    elif shape == "hex":
        pygame.draw.polygon(surface, colour, _polygon(centre, radius, 6, 0.0), width=width)
    else:  # the vortex never reaches this helper
        pygame.draw.circle(surface, colour, centre, int(radius), width=width)


def _draw_vortex(surface: pygame.Surface, centre: Tuple[int, int], radius: int) -> None:
    colours = (RobotColor.RED, RobotColor.BLUE, RobotColor.YELLOW, RobotColor.GREEN)
    cx, cy = centre
    for index, color in enumerate(colours):
        start = -math.pi / 2 + index * math.pi / 2
        points = [centre]
        for step in range(9):
            angle = start + (math.pi / 2) * step / 8
            points.append(
                (int(cx + math.cos(angle) * radius), int(cy + math.sin(angle) * radius))
            )
        pygame.draw.polygon(surface, color.rgb, points)
    pygame.draw.circle(surface, TOKEN_INK, centre, radius, width=max(2, radius // 7))
    pygame.draw.circle(surface, (238, 235, 228), centre, max(2, radius // 4))


def draw_target_token(
    surface: pygame.Surface,
    centre: Tuple[int, int],
    radius: int,
    color: Optional[RobotColor],
    shape: str,
) -> None:
    """A round target chip, like the printed tokens on the board."""
    if color is None or shape == "vortex":
        _draw_vortex(surface, centre, radius)
        return
    pygame.draw.circle(surface, color.rgb, centre, radius)
    pygame.draw.circle(
        surface,
        blend(color.rgb, (0, 0, 0), 0.42),
        centre,
        radius,
        width=max(1, radius // 7),
    )
    draw_chip_symbol(surface, shape, centre, radius * 0.55)


# --------------------------------------------------------------------------- #
# Widgets
# --------------------------------------------------------------------------- #
@dataclass
class Button:
    rect: pygame.Rect
    label: str
    shortcut: str
    action: Callable[[], None]
    tag: str
    enabled: bool = True
    hovered: bool = False

    def draw(self, surface: pygame.Surface, fonts: Fonts, active: bool = False) -> None:
        if not self.enabled:
            fill, border, text = (33, 37, 46), (44, 49, 60), TEXT_MUTED
        elif active:
            fill, border, text = blend(CARD, ACCENT, 0.18), ACCENT, TEXT
        elif self.hovered:
            fill, border, text = CARD_HOVER, blend(CARD_BORDER, ACCENT, 0.45), TEXT
        else:
            fill, border, text = CARD, CARD_BORDER, TEXT
        pygame.draw.rect(surface, fill, self.rect, border_radius=9)
        pygame.draw.rect(surface, border, self.rect, width=1, border_radius=9)
        label = fonts.get(14, bold=True).render(self.label, True, text)
        surface.blit(label, label.get_rect(midleft=(self.rect.x + 13, self.rect.centery)))
        if self.shortcut:
            key = fonts.get(11).render(self.shortcut, True, TEXT_MUTED)
            surface.blit(key, key.get_rect(midright=(self.rect.right - 12, self.rect.centery)))

    def hit(self, pos: Tuple[int, int]) -> bool:
        return self.enabled and self.rect.collidepoint(pos)


@dataclass
class Animation:
    """A robot slide, eased over its whole travel distance."""

    color: RobotColor
    start: Tuple[float, float]
    end: Tuple[float, float]
    duration: float
    elapsed: float = 0.0

    @property
    def fraction(self) -> float:
        if self.duration <= 0:
            return 1.0
        return min(1.0, self.elapsed / self.duration)

    def position(self) -> Tuple[float, float]:
        t = self.fraction
        eased = 1.0 - (1.0 - t) ** 3
        return (
            self.start[0] + (self.end[0] - self.start[0]) * eased,
            self.start[1] + (self.end[1] - self.start[1]) * eased,
        )


# --------------------------------------------------------------------------- #
# Game
# --------------------------------------------------------------------------- #
class Game:
    def __init__(self) -> None:
        pygame.init()
        pygame.display.set_caption("Ricochet Robots")
        self.fonts = Fonts()
        self.clock = pygame.time.Clock()

        self.screen: Optional[pygame.Surface] = None
        self.window_size = (0, 0)
        self.background: Optional[pygame.Surface] = None

        self.difficulty = "Classic"
        self.classic = False
        self.level_lists: Dict[str, List[Level]] = {}
        self.level_index = 0

        self.classic_template: Optional[Level] = None
        self.classic_chips: List[TargetChip] = []
        self.chip_order: List[int] = []
        self.chip_index = 0
        self.chips_won = 0
        self.total_moves = 0
        self.classic_round_awarded = False
        self.classic_finished = False

        self.engine: Optional[RicochetEngine] = None
        self.anim: Optional[Animation] = None
        self.solution: List[EngineMove] = []
        self.solution_step = 0
        self.solution_timer = 0.0
        self.solution_delay = 0.32
        self.hint: Optional[EngineMove] = None
        self.hint_timer = 0.0
        self.message = ""
        self.message_color = TEXT_DIM
        self.message_timer = 0.0
        self.hover_cell: Optional[Cell] = None
        self.preview_dest: Optional[Cell] = None

        self.buttons: List[Button] = []
        self.chip_rects: List[Tuple[pygame.Rect, RobotColor]] = []
        self.diff_rects: List[Tuple[pygame.Rect, str]] = []
        self.win_card_rect = pygame.Rect(0, 0, 0, 0)
        self.running = True

        self._start_classic_game(seed=1)

    # ------------------------------------------------------------------ #
    # Setup / layout
    # ------------------------------------------------------------------ #
    def _levels_for(self, difficulty: str) -> List[Level]:
        if difficulty not in self.level_lists:
            self.level_lists[difficulty] = default_levels(difficulty)
        return self.level_lists[difficulty]

    def _load_level(self, level: Level, index: Optional[int] = None, message: str = "") -> None:
        if index is not None:
            self.level_index = index
        self.engine = RicochetEngine(level)
        self.engine.compute_optimal()
        self.anim = None
        self.solution = []
        self.solution_step = 0
        self.hint = None
        self.hint_timer = 0.0
        self.preview_dest = None
        self._compute_geometry()
        self._bake_board()
        self._layout()
        pygame.display.set_caption(f"Ricochet Robots - {level.name}")
        if message:
            self._set_message(message, ACCENT)
        else:
            self.message = ""
            self.message_timer = 0.0

    # ------------------------------------------------------------------ #
    # Classic game (original board, 17 chips)
    # ------------------------------------------------------------------ #
    def _start_classic_game(self, message: str = "", seed: Optional[int] = None) -> None:
        self.difficulty = "Classic"
        self.classic = True
        self.classic_template = classic_level(seed=seed)
        self.classic_chips = list(self.classic_template.chips)
        self.chip_order = list(range(len(self.classic_chips)))
        random.Random(seed).shuffle(self.chip_order)
        self.chip_index = 0
        self.chips_won = 0
        self.total_moves = 0
        self.classic_round_awarded = False
        self.classic_finished = False
        self._load_classic_chip(
            dict(self.classic_template.starts),
            message=message or "Classic game - collect all 17 chips.",
        )

    def _load_classic_chip(self, robots: Dict[RobotColor, Cell], message: str = "") -> None:
        chip = self._current_chip()
        if chip is None or self.classic_template is None:
            return
        targets = {chip.color: chip.cell} if chip.color is not None else {}
        level = Level(
            name="Classic Board",
            width=16,
            height=16,
            starts=dict(robots),
            targets=targets,
            target_color=chip.color,
            walls=self.classic_template.walls,
            chips=self.classic_chips,
            goal=chip.cell,
        )
        self.classic_round_awarded = False
        self._load_level(
            level,
            index=self.chip_index,
            message=message or f"Chip {self.chip_index + 1} of 17.",
        )
        # Start each chip with its matching robot selected; helpers stay one
        # click (or number key) away.
        if chip.color is not None:
            self.engine.select_color(chip.color)

    def _current_chip(self) -> Optional[TargetChip]:
        if not self.classic_chips or not self.chip_order:
            return None
        if not 0 <= self.chip_index < len(self.chip_order):
            return None
        return self.classic_chips[self.chip_order[self.chip_index]]

    @staticmethod
    def _chip_label(chip: Optional[TargetChip]) -> str:
        if chip is None:
            return "Chip"
        if chip.color is None:
            return "Cosmic vortex"
        return f"{chip.color.name.capitalize()} {chip.shape}"

    def _award_classic_chip(self) -> None:
        if not self.classic or self.classic_round_awarded:
            return
        self.classic_round_awarded = True
        self.chips_won = min(17, self.chips_won + 1)
        self.total_moves += self.engine.move_count
        if self.chips_won >= 17:
            self.classic_finished = True
            self._set_message("All 17 chips collected.", SUCCESS, 6.0)
        else:
            self._set_message(
                f"{self._chip_label(self._current_chip())} collected.",
                SUCCESS,
                4.0,
            )

    def _advance_classic_chip(self) -> None:
        if self.classic_finished:
            return
        robots = dict(self.engine.robots)
        next_index = self.chip_index + 1
        if next_index >= len(self.chip_order):
            self.classic_finished = True
            return
        # A chip that a robot happens to rest on cannot start a 0-move round.
        for candidate in range(next_index, len(self.chip_order)):
            chip = self.classic_chips[self.chip_order[candidate]]
            if chip.cell not in robots.values():
                self.chip_order[next_index], self.chip_order[candidate] = (
                    self.chip_order[candidate],
                    self.chip_order[next_index],
                )
                break
        self.chip_index = next_index
        self._load_classic_chip(robots, message=f"Chip {next_index + 1} of 17.")

    def _compute_geometry(self) -> None:
        level = self.engine.level
        cell = min(
            MAX_CELL,
            BOARD_MAX_W // level.width,
            BOARD_MAX_H // level.height,
        )
        self.cell_px = max(MIN_CELL, cell)
        board_w = level.width * self.cell_px
        board_h = level.height * self.cell_px
        window_w = BOARD_MARGIN * 2 + board_w + PANEL_W
        window_h = max(WINDOW_H, board_h + BOARD_MARGIN * 2)
        self._resize(window_w, window_h)

        board_area_w = window_w - PANEL_W
        self.board_rect = pygame.Rect(
            (board_area_w - board_w) // 2,
            (window_h - board_h) // 2,
            board_w,
            board_h,
        )
        self.panel_rect = pygame.Rect(window_w - PANEL_W, 0, PANEL_W, window_h)
        self.win_card_rect = pygame.Rect(0, 0, min(420, board_w - 60), 168)
        self.win_card_rect.center = self.board_rect.center
        self._dim_surface = pygame.Surface(self.board_rect.size, pygame.SRCALPHA)
        self._dim_surface.fill((8, 10, 15, 120))

    def _resize(self, width: int, height: int) -> None:
        if (width, height) == self.window_size:
            return
        self.window_size = (width, height)
        self.screen = pygame.display.set_mode((width, height))
        self._build_background()

    def _build_background(self) -> None:
        width, height = self.window_size
        background = pygame.Surface((width, height))
        for y in range(height):
            colour = blend(BG_TOP, BG_BOTTOM, y / max(1, height - 1))
            pygame.draw.line(background, colour, (0, y), (width, y))
        panel_x = width - PANEL_W
        for y in range(0, height, 2):
            colour = blend(PANEL_TOP, PANEL_BOTTOM, y / max(1, height - 1))
            pygame.draw.rect(background, colour, (panel_x, y, PANEL_W, min(2, height - y)))
        pygame.draw.line(background, blend(PANEL_BOTTOM, (0, 0, 0), 0.45), (panel_x, 0), (panel_x, height))
        self.background = background

    def _layout(self) -> None:
        px = self.window_size[0] - PANEL_W + PANEL_PAD
        pw = PANEL_W - 2 * PANEL_PAD
        self.panel_x, self.panel_w = px, pw

        y = 26
        self.title_y = y
        y += 32 + 2
        self.subtitle_y = y
        y += 20 + 14
        self.header_divider_y = y
        y += 16

        self.difficulty_label_y = y
        y += 15 + 6
        gap = 5
        seg_w = (pw - gap * (len(DIFFICULTIES) - 1)) // len(DIFFICULTIES)
        self.diff_rects = []
        for i, key in enumerate(DIFFICULTIES):
            rect = pygame.Rect(px + i * (seg_w + gap), y, seg_w, 30)
            self.diff_rects.append((rect, key))
        y += 30 + 18

        self.goal_label_y = y
        y += 15 + 6
        self.goal_card = pygame.Rect(px, y, pw, 88)
        y += 88 + 16

        self.robot_label_y = y
        y += 15 + 6
        chips = len(self.engine.robots)
        chip_gap = 8
        chip_w = (pw - chip_gap * (chips - 1)) // max(1, chips)
        self.chip_rects = []
        for i, color in enumerate(c for c in RobotColor.all() if c in self.engine.robots):
            rect = pygame.Rect(px + i * (chip_w + chip_gap), y, chip_w, 50)
            self.chip_rects.append((rect, color))
        y += 50 + 18

        self.stats_tiles = [
            pygame.Rect(px, y, (pw - 10) // 2, 68),
            pygame.Rect(px + (pw - 10) // 2 + 10, y, (pw - 10) // 2, 68),
        ]
        y += 68 + 18

        # Bottom-anchored action area.
        footer_y = self.window_size[1] - 68
        self.footer_y = footer_y
        btn_h, btn_gap = 38, 9
        cols = (pw - btn_gap) // 2
        rows = 4
        buttons_top = footer_y - 20 - (rows * btn_h + (rows - 1) * btn_gap)
        self.status_y = self.stats_tiles[0].bottom + 12

        entries = [
            ("Undo", "Z", self._undo, "undo"),
            ("Reset", "R", self._reset, "reset"),
            ("Hint", "H", self._show_hint, "hint"),
            ("Solution", "S", self._toggle_solution, "solution"),
            ("New game" if self.classic else "New board", "G", self._generate_level, "generate"),
            ("Next chip" if self.classic else "Next board", "N", self._next_level, "next"),
            ("Previous", "P", self._previous_level, "previous"),
            ("Quit", "Q", self._quit, "quit"),
        ]
        self.buttons = []
        for i, (label, key, action, tag) in enumerate(entries):
            row, col = divmod(i, 2)
            rect = pygame.Rect(
                px + col * (cols + btn_gap),
                buttons_top + row * (btn_h + btn_gap),
                cols,
                btn_h,
            )
            self.buttons.append(Button(rect, label, key, action, tag))

    # ------------------------------------------------------------------ #
    # Board rendering
    # ------------------------------------------------------------------ #
    def _bake_board(self) -> None:
        """Render the static board (grid, walls, targets) once per level."""
        level = self.engine.level
        cell = self.cell_px
        width, height = level.width * cell, level.height * cell
        surface = pygame.Surface((width, height), pygame.SRCALPHA)
        surface.fill(BOARD_BASE)

        for y in range(level.height):
            for x in range(level.width):
                if (x + y) % 2 == 0:
                    pygame.draw.rect(surface, BOARD_TINT, (x * cell, y * cell, cell, cell))
        for x in range(level.width + 1):
            pygame.draw.line(surface, CELL_LINE, (x * cell, 0), (x * cell, height))
        for y in range(level.height + 1):
            pygame.draw.line(surface, CELL_LINE, (0, y * cell), (width, y * cell))

        if level.walls:
            # Wall pieces are plain line segments on the lattice between cells.
            # Square-ended rectangles exactly one cell edge long: no outline,
            # caps, bevel or shading that could read as a block.
            thick = max(3, cell // 16)
            if thick % 2 == 0:
                thick += 1
            offset = thick // 2
            for wx, wy, axis in level.walls:
                if axis == 0:
                    rect = pygame.Rect(wx * cell, wy * cell - offset, cell, thick)
                else:
                    rect = pygame.Rect(wx * cell - offset, wy * cell, thick, cell)
                pygame.draw.rect(surface, WALL, rect)


        radius = max(6, int(cell * 0.34))
        if level.chips:
            for chip in level.chips:
                centre = (
                    chip.cell.x * cell + cell // 2,
                    chip.cell.y * cell + cell // 2,
                )
                draw_target_token(surface, centre, radius, chip.color, chip.shape)
        else:
            for color, cell_pos in level.targets.items():
                centre = (
                    cell_pos.x * cell + cell // 2,
                    cell_pos.y * cell + cell // 2,
                )
                draw_target_token(
                    surface,
                    centre,
                    radius,
                    color,
                    TARGET_SHAPES.get(color, "circle"),
                )

        self._board_surface = surface

    def _draw_board(self) -> None:
        level = self.engine.level
        frame = self.board_rect.inflate(16, 16)
        pygame.draw.rect(self.screen, BOARD_SHADOW, frame.move(0, 7), border_radius=18)
        pygame.draw.rect(self.screen, BOARD_FRAME, frame, border_radius=14)
        self.screen.blit(self._board_surface, self.board_rect.topleft)

        if self.classic:
            self._draw_centre_chip()
        goal_cell = level.goal_cell()
        if goal_cell is not None:
            self._draw_goal_pulse(goal_cell, level.target_color)

        if self.preview_dest is not None and self.hint is None:
            self._draw_preview()
        if self.hint is not None:
            self._draw_hint()

        animated = self.anim.color if self.anim else None
        for color in RobotColor.all():
            if color not in self.engine.robots:
                continue
            if color == animated:
                continue
            pos = self.engine.robots[color]
            self._draw_robot(float(pos.x), float(pos.y), color, self.engine.active_color == color)
        if self.anim:
            self._draw_slide_trail(self.anim)
            self._draw_robot(
                *self.anim.position(),
                self.anim.color,
                self.engine.active_color == self.anim.color,
            )
        if self.engine.is_solved() and not self.anim:
            self._draw_win_card()

    def _draw_centre_chip(self) -> None:
        chip = self._current_chip()
        if chip is None:
            return
        centre = self.board_rect.center
        radius = max(12, int(self.cell_px * 0.55))
        pygame.draw.circle(self.screen, (48, 52, 61), centre, radius + 6)
        pygame.draw.circle(self.screen, BOARD_FRAME, centre, radius + 6, width=2)
        draw_target_token(self.screen, centre, radius, chip.color, chip.shape)

    def _draw_goal_pulse(self, cell: Cell, color: Optional[RobotColor]) -> None:
        pulse = 0.5 + 0.5 * math.sin(pygame.time.get_ticks() / 320.0)
        cs = self.cell_px
        rect = pygame.Rect(
            self.board_rect.x + cell.x * cs + 3,
            self.board_rect.y + cell.y * cs + 3,
            cs - 6,
            cs - 6,
        )
        rgb = color.rgb if color is not None else ACCENT
        ring = blend(BOARD_BASE, rgb, 0.45 + 0.3 * pulse)
        pygame.draw.rect(self.screen, ring, rect, width=3, border_radius=8)

    def _cell_center(self, x: float, y: float) -> Tuple[float, float]:
        cs = self.cell_px
        return (
            self.board_rect.x + x * cs + cs / 2,
            self.board_rect.y + y * cs + cs / 2,
        )

    def _draw_preview(self) -> None:
        robot = self.engine.active_robot()
        dest = self.preview_dest
        if dest is None:
            return
        cs = self.cell_px
        tint = pygame.Rect(
            self.board_rect.x + min(robot.x, dest.x) * cs,
            self.board_rect.y + min(robot.y, dest.y) * cs,
            (abs(dest.x - robot.x) + 1) * cs,
            (abs(dest.y - robot.y) + 1) * cs,
        )
        overlay = pygame.Surface((tint.width, tint.height), pygame.SRCALPHA)
        overlay.fill((255, 255, 255, 44))
        self.screen.blit(overlay, tint.topleft)
        start = self._cell_center(robot.x, robot.y)
        end = self._cell_center(dest.x, dest.y)
        draw_dashed_line(self.screen, (150, 155, 168), start, end, width=2)
        colour = self.engine.active_color
        pygame.draw.circle(self.screen, blend(BOARD_BASE, colour.rgb, 0.55),
                           (int(end[0]), int(end[1])), max(6, cs // 4), width=2)

    def _draw_hint(self) -> None:
        move = self.hint
        start_pos = self.engine.robots.get(move.color)
        if start_pos is None:
            return
        cs = self.cell_px
        cell = pygame.Rect(
            self.board_rect.x + move.to_cell.x * cs + 3,
            self.board_rect.y + move.to_cell.y * cs + 3,
            cs - 6,
            cs - 6,
        )
        accent = blend(BOARD_BASE, move.color.rgb, 0.75)
        pygame.draw.rect(self.screen, accent, cell, width=3, border_radius=8)
        start = self._cell_center(start_pos.x, start_pos.y)
        end = self._cell_center(move.to_cell.x, move.to_cell.y)
        draw_dashed_line(self.screen, move.color.darker(30), start, end, width=3, dash=10, gap=6)
        radius = max(5, cs // 5)
        pygame.draw.circle(self.screen, move.color.rgb, (int(end[0]), int(end[1])), radius, width=3)

    def _draw_slide_trail(self, anim: Animation) -> None:
        if anim.duration <= 0:
            return
        for offset, mix in ((0.10, 0.72), (0.20, 0.86)):
            t = max(0.0, anim.fraction - offset)
            if t <= 0:
                continue
            eased = 1.0 - (1.0 - t) ** 3
            ax = anim.start[0] + (anim.end[0] - anim.start[0]) * eased
            ay = anim.start[1] + (anim.end[1] - anim.start[1]) * eased
            cx, cy = self._cell_center(ax, ay)
            radius = int(self.cell_px * 0.31)
            pygame.draw.circle(
                self.screen,
                blend(anim.color.rgb, BOARD_BASE, mix),
                (int(cx), int(cy)),
                radius,
            )

    def _draw_robot(self, ax: float, ay: float, color: RobotColor, selected: bool) -> None:
        cs = self.cell_px
        cx, cy = self._cell_center(ax, ay)
        radius = max(7, int(cs * 0.32))
        if selected:
            pulse = 0.5 + 0.5 * math.sin(pygame.time.get_ticks() / 300.0)
            pygame.draw.circle(
                self.screen,
                blend(color.rgb, (255, 255, 255), 0.55),
                (int(cx), int(cy)),
                radius + 5 + int(2 * pulse),
                width=2,
            )
        pygame.draw.circle(self.screen, blend(BOARD_BASE, (0, 0, 0), 0.22), (int(cx + 1), int(cy + 3)), radius)
        pygame.draw.circle(self.screen, color.rgb, (int(cx), int(cy)), radius)
        pygame.draw.circle(self.screen, color.darker(45), (int(cx), int(cy)), radius, width=max(2, radius // 5))
        highlight = pygame.Rect(
            int(cx - radius * 0.62),
            int(cy - radius * 0.75),
            max(3, int(radius * 0.85)),
            max(2, int(radius * 0.55)),
        )
        pygame.draw.ellipse(self.screen, color.lighter(0.42), highlight)
        pygame.draw.circle(
            self.screen,
            color.lighter(0.75),
            (int(cx - radius * 0.34), int(cy - radius * 0.42)),
            max(2, radius // 5),
        )

    def _draw_win_card(self) -> None:
        self.screen.blit(self._dim_surface, self.board_rect.topleft)
        card = self.win_card_rect
        pygame.draw.rect(self.screen, (20, 24, 31), card, border_radius=16)
        pygame.draw.rect(self.screen, blend(CARD_BORDER, SUCCESS, 0.4), card, width=2, border_radius=16)
        centre_x = card.centerx
        moves = self.engine.move_count

        if self.classic:
            if self.classic_finished:
                title = "GAME COMPLETE"
                detail = f"all 17 chips  ·  {self.total_moves} moves"
                budget = "Press N for a new classic game"
            else:
                title = "CHIP COLLECTED"
                detail = f"{self._chip_label(self._current_chip())}  ·  {moves} moves"
                budget = "Press N for the next chip"
            draw_text(
                self.screen, title, self.fonts.get(30, True), SUCCESS,
                centre_x, card.y + 26, "midtop",
            )
            draw_text(
                self.screen, detail, self.fonts.get(17, True), TEXT,
                centre_x, card.y + 74, "midtop",
            )
            draw_text(
                self.screen, budget, self.fonts.get(13), TEXT_DIM,
                centre_x, card.y + 118, "midtop",
            )
            return

        draw_text(self.screen, "SOLVED", self.fonts.get(30, True), SUCCESS, centre_x, card.y + 26, "midtop")
        optimal = self.engine.optimal_moves()
        if optimal is None:
            detail = f"{moves} moves"
        elif moves <= optimal:
            detail = f"{moves} moves  ·  optimal"
        else:
            detail = f"{moves} moves  ·  optimal {optimal}"
        draw_text(self.screen, detail, self.fonts.get(17, True), TEXT, centre_x, card.y + 74, "midtop")

        budget = "Press N for the next board   ·   R to replay"
        draw_text(self.screen, budget, self.fonts.get(13), TEXT_DIM, centre_x, card.y + 118, "midtop")

    # ------------------------------------------------------------------ #
    # Panel rendering
    # ------------------------------------------------------------------ #
    def _draw_panel(self) -> None:
        px, pw = self.panel_x, self.panel_w
        level = self.engine.level

        draw_text(self.screen, "Ricochet Robots", self.fonts.get(27, True), TEXT, px, self.title_y)
        if self.classic:
            if self.classic_finished:
                subtitle = "Classic board   ·   all 17 chips collected"
            else:
                subtitle = (
                    f"Classic board   ·   chip {self.chip_index + 1} of 17"
                    f"   ·   {self.chips_won} collected"
                )
        else:
            count = len(self._levels_for(self.difficulty))
            subtitle = f"{level.name}   ·   board {self.level_index + 1} of {count}"
        draw_text(self.screen, subtitle, self.fonts.get(13), TEXT_DIM, px, self.subtitle_y)
        pygame.draw.line(
            self.screen, DIVIDER, (px, self.header_divider_y),
            (px + pw, self.header_divider_y), width=1,
        )

        draw_text(self.screen, "DIFFICULTY", self.fonts.get(11, True), TEXT_MUTED,
                  px, self.difficulty_label_y)
        for rect, key in self.diff_rects:
            active = key == self.difficulty
            hovered = rect.collidepoint(pygame.mouse.get_pos())
            if active:
                fill, border, text = blend(CARD, ACCENT, 0.85), ACCENT, (14, 20, 28)
            elif hovered:
                fill, border, text = CARD_HOVER, blend(CARD_BORDER, ACCENT, 0.4), TEXT_DIM
            else:
                fill, border, text = CARD, CARD_BORDER, TEXT_DIM
            pygame.draw.rect(self.screen, fill, rect, border_radius=8)
            pygame.draw.rect(self.screen, border, rect, width=1, border_radius=8)
            draw_text(self.screen, key, self.fonts.get(13, True), text, rect.centerx, rect.centery, "center")

        self._draw_goal_card()
        self._draw_robot_chips()
        self._draw_stats()
        self._draw_status()
        self._sync_buttons()
        for button in self.buttons:
            active = button.tag == "solution" and bool(self.solution)
            button.draw(self.screen, self.fonts, active=active)

        draw_text(self.screen, "Arrow keys slide the active robot", self.fonts.get(12),
                  TEXT_MUTED, px, self.footer_y)
        draw_text(self.screen, "Click a robot on the board to switch", self.fonts.get(12),
                  TEXT_MUTED, px, self.footer_y + 20)

    def _draw_goal_card(self) -> None:
        level = self.engine.level
        px = self.panel_x
        draw_text(
            self.screen,
            "CHIP" if self.classic else "GOAL",
            self.fonts.get(11, True),
            TEXT_MUTED,
            px,
            self.goal_label_y,
        )
        card = self.goal_card
        pygame.draw.rect(self.screen, CARD, card, border_radius=12)
        pygame.draw.rect(self.screen, CARD_BORDER, card, width=1, border_radius=12)
        if self.classic:
            chip = self._current_chip()
            if chip is None:
                return
            disc = (card.x + 40, card.centery)
            pygame.draw.circle(self.screen, (27, 31, 39), disc, 28)
            draw_target_token(self.screen, disc, 21, chip.color, chip.shape)
            if chip.color is None:
                title = "Cosmic vortex"
                subtitle = "any robot can land on this chip"
            else:
                title = f"{chip.color.name.capitalize()} {chip.shape}"
                subtitle = f"land the {chip.color.name.lower()} robot on this chip"
            draw_text(self.screen, title, self.fonts.get(17, True), TEXT,
                      card.x + 78, card.y + 22)
            draw_text(self.screen, subtitle, self.fonts.get(13), TEXT_DIM,
                      card.x + 78, card.y + 48)
            self._draw_chip_pips(card)
            return
        goal = level.target_color
        if goal is None:
            draw_text(self.screen, "All robots", self.fonts.get(17, True), TEXT,
                      card.x + 20, card.y + 22)
            draw_text(self.screen, "land every robot on its target", self.fonts.get(13),
                      TEXT_DIM, card.x + 20, card.y + 48)
            return
        disc = (card.x + 40, card.centery)
        pygame.draw.circle(self.screen, (27, 31, 39), disc, 28)
        draw_target_token(
            self.screen,
            disc,
            21,
            goal,
            TARGET_SHAPES.get(goal, "circle"),
        )
        draw_text(self.screen, f"{goal.name.capitalize()} robot", self.fonts.get(17, True), TEXT,
                  card.x + 78, card.y + 22)
        draw_text(self.screen, "land it on the matching target", self.fonts.get(13), TEXT_DIM,
                  card.x + 78, card.y + 48)

    def _draw_chip_pips(self, card: pygame.Rect) -> None:
        """The 17-chip deck: green collected, accent current, grey to come."""
        total = len(self.chip_order)
        if total == 0:
            return
        step = min(12, (card.right - 16 - (card.x + 78)) // total)
        radius = max(2, min(3, step // 3))
        x = card.x + 78 + step // 2
        y = card.bottom - 12
        for index in range(total):
            if index < self.chip_index or (
                index == self.chip_index and self.classic_round_awarded
            ):
                colour = SUCCESS
            elif index == self.chip_index:
                colour = ACCENT
            else:
                colour = CARD_BORDER
            pygame.draw.circle(self.screen, colour, (x, y), radius)
            x += step

    def _draw_robot_chips(self) -> None:
        px = self.panel_x
        draw_text(self.screen, "ROBOT", self.fonts.get(11, True), TEXT_MUTED, px, self.robot_label_y)
        for rect, color in self.chip_rects:
            selected = color == self.engine.active_color
            hovered = rect.collidepoint(pygame.mouse.get_pos())
            fill = blend(CARD, color.rgb, 0.16 if selected else 0.06)
            if hovered and not selected:
                fill = blend(fill, color.rgb, 0.12)
            pygame.draw.rect(self.screen, fill, rect, border_radius=11)
            border = (255, 255, 255) if selected else CARD_BORDER
            pygame.draw.rect(self.screen, border, rect, width=2 if selected else 1, border_radius=11)
            pygame.draw.circle(self.screen, color.rgb, rect.center, 14)
            pygame.draw.circle(self.screen, color.lighter(0.55), rect.center, 14, width=2)
            number = RobotColor.all().index(color) + 1
            draw_text(self.screen, str(number), self.fonts.get(11, True), TEXT_MUTED,
                      rect.x + 8, rect.y + 6)

    def _draw_stats(self) -> None:
        moves = self.engine.move_count
        optimal = self.engine.optimal_moves()
        good = self.engine.is_solved() and optimal is not None and moves <= optimal
        self._draw_stat_tile(self.stats_tiles[0], "MOVES", str(moves), SUCCESS if good else TEXT)
        if optimal is None:
            optimal_text, optimal_colour = "—", TEXT_MUTED
        else:
            optimal_text = str(optimal)
            optimal_colour = ACCENT
            if moves > optimal:
                optimal_text = f"{optimal}  (+{moves - optimal})"
                optimal_colour = WARNING
        self._draw_stat_tile(self.stats_tiles[1], "OPTIMAL", optimal_text, optimal_colour)

    def _draw_stat_tile(self, rect: pygame.Rect, label: str, value: str,
                        colour: Tuple[int, int, int]) -> None:
        pygame.draw.rect(self.screen, CARD, rect, border_radius=12)
        pygame.draw.rect(self.screen, CARD_BORDER, rect, width=1, border_radius=12)
        draw_text(self.screen, label, self.fonts.get(11, True), TEXT_MUTED, rect.x + 14, rect.y + 12)
        draw_text(self.screen, value, self.fonts.get(24, True), colour,
                  rect.x + 14, rect.bottom - 12, "bottomleft")

    def _status_text(self) -> Tuple[str, Tuple[int, int, int]]:
        if self.solution:
            return f"Playing solution  ·  {self.solution_step} / {len(self.solution)}", ACCENT
        if self.message and self.message_timer > 0:
            return self.message, self.message_color
        if self.hint is not None:
            return (
                f"Hint: {self.hint.color.name.capitalize()} robot goes {self.hint.direction.name.lower()}",
                self.hint.color.lighter(0.2),
            )
        if self.classic_finished:
            return "All 17 chips collected.", SUCCESS
        return "", TEXT_DIM

    def _draw_status(self) -> None:
        text, colour = self._status_text()
        if not text:
            return
        font = self.fonts.get(13, True)
        for index, line in enumerate(wrap_text(text, font, self.panel_w)):
            draw_text(
                self.screen,
                line,
                font,
                colour,
                self.panel_x,
                self.status_y + index * 18,
            )

    def _sync_buttons(self) -> None:
        solved = self.engine.is_solved()
        round_over = self.classic and self.classic_round_awarded
        for button in self.buttons:
            if button.tag == "undo":
                button.enabled = (
                    bool(self.engine.history)
                    and self.anim is None
                    and not round_over
                )
            elif button.tag in ("hint", "solution"):
                button.enabled = not solved
            elif self.classic and button.tag == "next":
                button.enabled = self.anim is None and (
                    solved or self.classic_finished
                )
            elif self.classic and button.tag == "previous":
                button.enabled = False
            else:
                button.enabled = True

    # ------------------------------------------------------------------ #
    # Actions
    # ------------------------------------------------------------------ #
    def _set_message(self, text: str, colour: Tuple[int, int, int] = TEXT_DIM, seconds: float = 4.0) -> None:
        self.message = text
        self.message_color = colour
        self.message_timer = seconds

    def _select_color(self, color: RobotColor) -> None:
        if color not in self.engine.robots:
            return
        self.engine.select_color(color)
        self._set_message(f"{color.name.capitalize()} robot selected.", TEXT_DIM, 2.5)

    def _launch(self, direction: Direction) -> None:
        if self.engine.is_solved() or self.anim is not None:
            return
        if self.solution:
            self._stop_solution(silent=True)
        color = self.engine.active_color
        if not self.engine.can_move(color, direction):
            self._set_message("Blocked - that robot cannot move that way.", WARNING, 2.5)
            return
        start = self.engine.active_robot()
        destination = self.engine.slide(color, direction)
        self.engine.launch(direction, color)
        cells = abs(destination.x - start.x) + abs(destination.y - start.y)
        self.anim = Animation(
            color,
            (float(start.x), float(start.y)),
            (float(destination.x), float(destination.y)),
            duration=0.05 + 0.05 * cells,
        )
        self.hint = None
        self.preview_dest = None
        if self.engine.is_solved():
            self.solution = []
            self.solution_step = 0
            if self.classic:
                self._award_classic_chip()
            else:
                self._set_message("Target reached.", SUCCESS, 3.0)
        else:
            straight = self.engine.on_target_without_ricochet()
            if straight is not None and straight == color:
                self._set_message(
                    f"{straight.name.capitalize()} robot landed straight - "
                    "it must ricochet at least once.",
                    WARNING,
                    4.0,
                )

    def _undo(self) -> None:
        if self.classic and self.engine.is_solved():
            self._set_message("Chip collected - press N for the next chip.", TEXT_DIM, 2.5)
            return
        self._stop_solution(silent=True)
        self.anim = None
        self.preview_dest = None
        if self.engine.undo():
            self.hint = None
            self._set_message("Move undone.", TEXT_DIM, 2.5)
        else:
            self._set_message("Nothing to undo yet.", TEXT_DIM, 2.5)

    def _reset(self) -> None:
        retry = self.classic and self.classic_round_awarded
        if retry:
            # Take the chip back so the player can retry the round.
            self.classic_round_awarded = False
            self.chips_won = max(0, self.chips_won - 1)
            self.total_moves = max(0, self.total_moves - self.engine.move_count)
            self.classic_finished = False
        self._stop_solution(silent=True)
        self.engine.reset()
        self.anim = None
        self.hint = None
        self.hint_timer = 0.0
        self.preview_dest = None
        message = "Chip reset - try again." if retry else "Board reset."
        self._set_message(message, TEXT_DIM, 2.5)

    def _show_hint(self) -> None:
        if self.engine.is_solved():
            self._set_message("This board is already solved.", SUCCESS, 2.5)
            return
        move = self.engine.hint()
        if move is None:
            self._set_message("No solution found from this position.", WARNING, 3.0)
            return
        self.hint = move
        self.hint_timer = 12.0
        self._set_message(
            f"Hint: move the {move.color.name.lower()} robot {move.direction.name.lower()}.",
            ACCENT,
            4.0,
        )

    def _toggle_solution(self) -> None:
        if self.solution:
            self._stop_solution()
            return
        if self.engine.is_solved():
            return
        path = self.engine.solve_current()
        if not path:
            self._set_message("No solution found from this position.", WARNING, 3.0)
            return
        self.solution = list(path)
        self.solution_step = 0
        self.solution_timer = 0.45
        self.hint = None
        self.preview_dest = None
        self._set_message(f"Playing the {len(path)}-move solution.", ACCENT, 3.0)

    def _stop_solution(self, silent: bool = False) -> None:
        if not self.solution:
            return
        self.solution = []
        self.solution_step = 0
        if not silent:
            self._set_message("Solution stopped.", TEXT_DIM, 2.5)

    def _set_difficulty(self, key: str) -> None:
        if key == self.difficulty:
            return
        self.difficulty = key
        self.classic = key == "Classic"
        if self.classic:
            self._start_classic_game(message="Classic game - collect all 17 chips.")
            return
        levels = self._levels_for(key)
        self._load_level(levels[0], index=0, message=f"{key} boards")

    def _generate_level(self) -> None:
        if self.classic:
            self._start_classic_game(message="New classic game.")
            return
        level = generate_level(self.difficulty, avoid_color=self.engine.level.target_color)
        levels = self._levels_for(self.difficulty)
        levels.insert(self.level_index + 1, level)
        self._load_level(level, index=self.level_index + 1, message="New random board.")

    def _next_level(self) -> None:
        if self.anim is not None:
            return
        if self.classic:
            if self.classic_finished:
                self._start_classic_game(message="New classic game - chips reshuffled.")
            elif self.engine.is_solved():
                self._advance_classic_chip()
            else:
                self._set_message("Collect the current chip first.", WARNING, 2.5)
            return
        levels = self._levels_for(self.difficulty)
        index = (self.level_index + 1) % len(levels)
        self._load_level(levels[index], index=index)

    def _previous_level(self) -> None:
        if self.classic:
            self._set_message("Previous chips are not available in a classic game.", TEXT_DIM, 2.5)
            return
        levels = self._levels_for(self.difficulty)
        index = (self.level_index - 1) % len(levels)
        self._load_level(levels[index], index=index)

    def _quit(self) -> None:
        self.running = False

    # ------------------------------------------------------------------ #
    # Input
    # ------------------------------------------------------------------ #
    def _handle_events(self) -> None:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
            elif event.type == pygame.KEYDOWN:
                self._on_key(event.key)
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                self._on_click(event.pos)
            elif event.type == pygame.MOUSEMOTION:
                self._update_hover(event.pos)

    def _on_key(self, key: int) -> None:
        if key == pygame.K_q:
            self.running = False
            return
        if key == pygame.K_ESCAPE:
            if self.solution:
                self._stop_solution()
            else:
                self.running = False
            return
        if key == pygame.K_s:
            self._toggle_solution()
            return
        if key == pygame.K_z:
            self._undo()
            return
        if key == pygame.K_r:
            self._reset()
            return
        if key == pygame.K_h:
            self._show_hint()
            return
        if key == pygame.K_g:
            self._generate_level()
            return
        if key == pygame.K_n:
            self._next_level()
            return
        if key == pygame.K_p:
            self._previous_level()
            return
        if self.solution or self.anim is not None:
            return
        if key in (pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4):
            colors = [c for c in RobotColor.all() if c in self.engine.robots]
            index = key - pygame.K_1
            if index < len(colors):
                self._select_color(colors[index])
            return
        directions = {
            pygame.K_LEFT: Direction.LEFT,
            pygame.K_RIGHT: Direction.RIGHT,
            pygame.K_UP: Direction.UP,
            pygame.K_DOWN: Direction.DOWN,
        }
        if key in directions:
            self._launch(directions[key])

    def _on_click(self, pos: Tuple[int, int]) -> None:
        for rect, color in self.chip_rects:
            if rect.collidepoint(pos):
                self._select_color(color)
                return
        for rect, key in self.diff_rects:
            if rect.collidepoint(pos):
                self._set_difficulty(key)
                return
        for button in self.buttons:
            if button.hit(pos):
                button.action()
                return
        if self.engine.is_solved() and not self.anim:
            if self.win_card_rect.collidepoint(pos):
                self._next_level()
                return
        if self.board_rect.collidepoint(pos):
            self._click_board(pos)

    def _click_board(self, pos: Tuple[int, int]) -> None:
        if self.engine.is_solved() or self.anim is not None or self.solution:
            return
        level = self.engine.level
        cell = Cell(
            (pos[0] - self.board_rect.x) // self.cell_px,
            (pos[1] - self.board_rect.y) // self.cell_px,
        )
        if not (0 <= cell.x < level.width and 0 <= cell.y < level.height):
            return
        for color, robot in self.engine.robots.items():
            if robot == cell:
                self._select_color(color)
                return
        robot = self.engine.active_robot()
        if cell.x == robot.x and cell.y != robot.y:
            direction = Direction.DOWN if cell.y > robot.y else Direction.UP
        elif cell.y == robot.y and cell.x != robot.x:
            direction = Direction.RIGHT if cell.x > robot.x else Direction.LEFT
        else:
            return
        self._launch(direction)

    def _update_hover(self, pos: Optional[Tuple[int, int]] = None) -> None:
        if pos is None:
            pos = pygame.mouse.get_pos()
        self.hover_cell = None
        self.preview_dest = None
        if not self.board_rect.collidepoint(pos):
            return
        if self.engine.is_solved() or self.anim is not None or self.solution:
            return
        level = self.engine.level
        cell = Cell(
            (pos[0] - self.board_rect.x) // self.cell_px,
            (pos[1] - self.board_rect.y) // self.cell_px,
        )
        if not (0 <= cell.x < level.width and 0 <= cell.y < level.height):
            return
        self.hover_cell = cell
        robot = self.engine.active_robot()
        if cell.x == robot.x and cell.y != robot.y:
            direction = Direction.DOWN if cell.y > robot.y else Direction.UP
        elif cell.y == robot.y and cell.x != robot.x:
            direction = Direction.RIGHT if cell.x > robot.x else Direction.LEFT
        else:
            return
        if self.engine.can_move(self.engine.active_color, direction):
            self.preview_dest = self.engine.slide(self.engine.active_color, direction)

    # ------------------------------------------------------------------ #
    # Update / run
    # ------------------------------------------------------------------ #
    def update(self, dt: float) -> None:
        if self.message_timer > 0:
            self.message_timer = max(0.0, self.message_timer - dt)
        if self.hint_timer > 0:
            self.hint_timer = max(0.0, self.hint_timer - dt)
            if self.hint_timer == 0:
                self.hint = None

        if self.anim is not None:
            self.anim.elapsed += dt
            if self.anim.elapsed >= self.anim.duration:
                self.anim = None

        if self.solution and self.anim is None:
            self.solution_timer -= dt
            if self.solution_timer <= 0:
                move = self.solution[self.solution_step]
                current = self.engine.robots.get(move.color)
                if current == move.from_cell and self.engine.launch(move.direction, move.color):
                    destination = self.engine.robots[move.color]
                    cells = abs(destination.x - current.x) + abs(destination.y - current.y)
                    self.anim = Animation(
                        move.color,
                        (float(current.x), float(current.y)),
                        (float(destination.x), float(destination.y)),
                        duration=0.05 + 0.05 * cells,
                    )
                    self.solution_step += 1
                    self.solution_timer = self.solution_delay
                    if self.solution_step >= len(self.solution):
                        self.solution = []
                        self.solution_step = 0
                        if self.engine.is_solved():
                            if self.classic:
                                self._award_classic_chip()
                            else:
                                self._set_message("Solution complete - target reached.", SUCCESS, 4.0)
                else:
                    self._stop_solution()
                    self._set_message("Playback stopped - the move was blocked.", WARNING, 3.0)

        if self.board_rect.collidepoint(pygame.mouse.get_pos()):
            self._update_hover(pygame.mouse.get_pos())
        else:
            self.hover_cell = None
            self.preview_dest = None

    def draw(self) -> None:
        self.screen.blit(self.background, (0, 0))
        self._draw_board()
        self._draw_panel()
        pygame.display.flip()

    def run(self) -> None:
        while self.running:
            dt = min(self.clock.tick(FPS) / 1000.0, 0.05)
            self._handle_events()
            if not self.running:
                break
            self.update(dt)
            self.draw()
        pygame.quit()


def main() -> None:
    try:
        Game().run()
    except Exception:  # pragma: no cover - last-resort crash guard
        import traceback

        traceback.print_exc()
        pygame.quit()
        sys.exit(1)


if __name__ == "__main__":
    main()
