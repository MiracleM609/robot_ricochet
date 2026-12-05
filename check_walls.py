"""Pixel-level proof that walls are thin lines on the cell lattice.

Run with:  python3.12 check_walls.py

For every built-in board plus one generated board per difficulty it renders
the real game frame offscreen (SDL dummy driver) and checks, against
``level.walls``.  Previews are produced by ``Game.draw()`` - the same method
the live window runs - so there is no second rendering path to drift.  It
saves preview_easy.png, preview_medium.png and preview_insane.png at the real
window size, then reloads those exact files and runs the same
wall/interior/edge/robot/target assertions on them:

* every lattice segment has dark wall-coloured pixels on its grid line,
* no cell interior contains wall-coloured fill (no cube-like tiles),
* the perpendicular wall footprint stays thin (a few pixels, not a cell),
* lattice lines without a wall - including all four borders - stay clear,
* target tiles, robot sprites and the goal pulse stay inside their cells.

Exits non-zero and prints per-board, per-segment detail on any failure.
"""

import os
import sys

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import pygame

import game
from engine import classic_level, default_levels, generate_level

FRACS = (0.2, 0.35, 0.5, 0.65, 0.8)
PREVIEWS = [
    ("preview_easy.png", "Easy", 0),
    ("preview_medium.png", "Medium", 2),
    ("preview_insane.png", "Insane", 0),
]
FAILS = []


def dist(a, b):
    return max(abs(a[i] - b[i]) for i in range(3))


def wallish(px):
    return dist(px, game.WALL) <= 8


class Frame:
    def __init__(self, surface):
        self.surface = surface
        self.width = surface.get_width()
        self.height = surface.get_height()
        self.stride = self.width * 3
        self.buf = pygame.image.tobytes(surface, "RGB")

    def at(self, x, y):
        if not (0 <= x < self.width and 0 <= y < self.height):
            return None
        i = y * self.stride + x * 3
        return (self.buf[i], self.buf[i + 1], self.buf[i + 2])


def has_wall_on_line(frame, x, y, axis, frac, cell):
    """True if a wall pixel sits on the lattice line at the given fraction."""
    if axis == 0:
        sx = int(round((x + frac) * cell))
        sy = y * cell
        for d in (-2, -1, 0, 1, 2):
            px = frame.at(sx, sy + d)
            if px is not None and wallish(px):
                return True
    else:
        sx = x * cell
        sy = int(round((y + frac) * cell))
        for d in (-2, -1, 0, 1, 2):
            px = frame.at(sx + d, sy)
            if px is not None and wallish(px):
                return True
    return False


def thickness(frame, x, y, axis, cell):
    """Contiguous wall-coloured run measured across the line at its middle."""
    if axis == 0:
        sx, sy = int((x + 0.5) * cell), y * cell
        if frame.at(sx, sy) is None or not wallish(frame.at(sx, sy)):
            return 0
        lo = sy
        while frame.at(sx, lo - 1) is not None and wallish(frame.at(sx, lo - 1)):
            lo -= 1
        hi = sy
        while frame.at(sx, hi + 1) is not None and wallish(frame.at(sx, hi + 1)):
            hi += 1
        return hi - lo + 1
    sx, sy = x * cell, int((y + 0.5) * cell)
    if frame.at(sx, sy) is None or not wallish(frame.at(sx, sy)):
        return 0
    lo = sx
    while frame.at(lo - 1, sy) is not None and wallish(frame.at(lo - 1, sy)):
        lo -= 1
    hi = sx
    while frame.at(hi + 1, sy) is not None and wallish(frame.at(hi + 1, sy)):
        hi += 1
    return hi - lo + 1


def core_blob(frame, color, cell_rect, scan):
    """Connected core-colour blob containing the cell centre, plus its bbox."""
    start = (cell_rect.centerx, cell_rect.centery)
    seen = {start}
    stack = [start]
    bbox = pygame.Rect(start[0], start[1], 1, 1)
    pixels = 0
    while stack:
        x, y = stack.pop()
        px = frame.at(x, y)
        if px is None or dist(px, color.rgb) > 20:
            continue
        pixels += 1
        bbox.union_ip(pygame.Rect(x, y, 1, 1))
        for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            if (nx, ny) in seen or not scan.collidepoint(nx, ny):
                continue
            seen.add((nx, ny))
            stack.append((nx, ny))
    return bbox, pixels


def changed_pixels(a, b, width, height):
    """All (x, y) whose RGB bytes differ between two screen buffers."""
    stride = width * 3
    out = []
    for y in range(height):
        start = y * stride
        row_a = a[start : start + stride]
        row_b = b[start : start + stride]
        if row_a == row_b:
            continue
        for x in range(width):
            i = x * 3
            if row_a[i : i + 3] != row_b[i : i + 3]:
                out.append((x, y))
    return out


def check_frame(name, board_frame, cell, level, screen_frame, board_rect, g, pulse=True, overlay_cells=frozenset()):
    walls = set(level.walls)
    width, height = level.width, level.height

    # --- 1. every wall segment is drawn on its grid line ----------------- #
    seg_ok = 0
    widths = []
    for x, y, axis in level.walls:
        missing = [
            f
            for f in FRACS
            if not has_wall_on_line(board_frame, x, y, axis, f, cell)
        ]
        if missing:
            FAILS.append(
                f"{name}: wall segment ({x},{y},{axis}) missing wall pixels at "
                f"fractions {missing}"
            )
        else:
            seg_ok += 1
        widths.append(thickness(board_frame, x, y, axis, cell))
    max_width = max(widths) if widths else 0
    if max_width > 10 or max_width > cell * 0.25:
        FAILS.append(
            f"{name}: wall footprint too thick ({max_width}px at cell {cell})"
        )

    # --- 2. no wall fill inside any cell --------------------------------- #
    inset = max(2, cell // 6)
    dirty_cells = []
    for cy in range(height):
        for cx in range(width):
            if (cx, cy) in overlay_cells:
                continue
            centre_x = cx * cell + cell // 2
            centre_y = cy * cell + cell // 2
            dirty = False
            for yy in range(centre_y - inset, centre_y + inset + 1):
                for xx in range(centre_x - inset, centre_x + inset + 1):
                    px = board_frame.at(xx, yy)
                    if px is not None and wallish(px):
                        dirty = True
                        break
                if dirty:
                    break
            if dirty:
                dirty_cells.append((cx, cy))
    for cx, cy in dirty_cells:
        FAILS.append(f"{name}: wall-coloured fill inside cell ({cx},{cy})")
    cells_ok = width * height - len(dirty_cells)

    # --- 3. lattice lines without a wall stay clear ---------------------- #
    lines_ok = 0
    border_lines = 0
    border_checked = 0
    for y in range(height + 1):
        for x in range(width):
            if (x, y, 0) in walls:
                continue
            is_border = y in (0, height)
            if has_wall_on_line(board_frame, x, y, 0, 0.5, cell):
                FAILS.append(f"{name}: stray wall on horizontal line ({x},{y})")
            else:
                lines_ok += 1
            if is_border:
                border_lines += 1
                border_checked += 1
    for x in range(width + 1):
        for y in range(height):
            if (x, y, 1) in walls:
                continue
            is_border = x in (0, width)
            if has_wall_on_line(board_frame, x, y, 1, 0.5, cell):
                FAILS.append(f"{name}: stray wall on vertical line ({x},{y})")
            else:
                lines_ok += 1
            if is_border:
                border_lines += 1
                border_checked += 1

    # --- 4. target tokens are drawn inside their cells ------------------- #
    if level.chips:
        target_specs = [(chip.color, chip.cell, chip.shape) for chip in level.chips]
    else:
        target_specs = [
            (color, c, game.TARGET_SHAPES.get(color, "circle"))
            for color, c in level.targets.items()
        ]
    targets_ok = 0
    for color, c, shape in target_specs:
        label = "vortex" if color is None else color.name
        cell_rect = pygame.Rect(c.x * cell, c.y * cell, cell, cell)
        inner = cell_rect.inflate(-4, -4)
        palette = [color.rgb] if color is not None else [rc.rgb for rc in game.RobotColor.all()]
        hits = 0
        for yy in range(inner.top, inner.bottom):
            for xx in range(inner.left, inner.right):
                px = board_frame.at(xx, yy)
                if px is not None and any(dist(px, rgb) <= 35 for rgb in palette):
                    hits += 1
        min_hits = max(30, int(cell * cell * 0.04))
        if hits < min_hits:
            FAILS.append(
                f"{name}: target {label} {shape} not drawn at ({c.x},{c.y})"
            )
            continue
        leak = False
        band = []
        for by in range(cell_rect.top - 2, cell_rect.bottom + 2):
            band += [(cell_rect.left - 2, by), (cell_rect.left - 1, by)]
            band += [(cell_rect.right, by), (cell_rect.right + 1, by)]
        for bx in range(cell_rect.left - 2, cell_rect.right + 2):
            band += [(bx, cell_rect.top - 2), (bx, cell_rect.top - 1)]
            band += [(bx, cell_rect.bottom), (bx, cell_rect.bottom + 1)]
        for bx, by in band:
            px = board_frame.at(bx, by)
            if px is not None and any(dist(px, rgb) <= 35 for rgb in palette):
                leak = True
                break
        if leak:
            FAILS.append(f"{name}: target {label} paints outside ({c.x},{c.y})")
        else:
            targets_ok += 1

    # --- 5. robot sprites stay inside their cells ------------------------ #
    robots_ok = 0
    for color, pos in g.engine.robots.items():
        cell_rect = pygame.Rect(
            board_rect.x + pos.x * cell,
            board_rect.y + pos.y * cell,
            cell,
            cell,
        )
        scan = cell_rect.inflate(cell, cell)
        bbox, core_pixels = core_blob(screen_frame, color, cell_rect, scan)
        if core_pixels < 20:
            FAILS.append(
                f"{name}: robot {color.name} has no core pixels at ({pos.x},{pos.y})"
            )
        elif not cell_rect.contains(bbox):
            FAILS.append(
                f"{name}: robot {color.name} paints outside its cell "
                f"(sprite {bbox} vs cell {cell_rect})"
            )
        else:
            robots_ok += 1

    # --- 6. goal pulse stays inside the goal cell ------------------------ #
    goal = level.target_color
    pulse_ok = False
    if pulse and goal is not None and goal in level.targets:
        goal_cell = level.targets[goal]
        goal_rect = pygame.Rect(
            board_rect.x + goal_cell.x * cell,
            board_rect.y + goal_cell.y * cell,
            cell,
            cell,
        )
        real_ticks = pygame.time.get_ticks
        pygame.time.get_ticks = lambda: 777
        try:
            g.draw()
            with_pulse = pygame.image.tobytes(g.screen, "RGB")
            g._draw_goal_pulse = lambda *args, **kwargs: None
            g.draw()
            without = pygame.image.tobytes(g.screen, "RGB")
        finally:
            del g.__dict__["_draw_goal_pulse"]
            pygame.time.get_ticks = real_ticks
        changed = changed_pixels(
            with_pulse, without, g.screen.get_width(), g.screen.get_height()
        )
        outside = [p for p in changed if not goal_rect.collidepoint(p)]
        if not changed:
            FAILS.append(f"{name}: goal pulse not drawn")
        elif outside:
            FAILS.append(
                f"{name}: goal pulse paints {len(outside)}px outside its cell "
                f"({outside[:5]})"
            )
        else:
            pulse_ok = True
        g.draw()

    print(
        f"{name:22} walls {seg_ok}/{len(level.walls)}  "
        f"interiors {cells_ok}/{width * height}  "
        f"width {max_width}px (cell {cell})  "
        f"free lines {lines_ok} (border {border_checked})  "
        f"targets {targets_ok}/{len(target_specs)}  "
        f"robots {robots_ok}/{len(g.engine.robots)}  "
        f"pulse {'ok' if pulse_ok else ('n/a' if not pulse else 'FAIL')}"
    )


def main():
    pygame.init()

    g = game.Game()
    boards = []
    for diff in ["Easy", "Medium", "Hard", "Insane"]:
        for i, level in enumerate(default_levels(diff)):
            boards.append((f"{diff} {level.name}", diff, level, i))
    for diff in ["Easy", "Medium", "Hard", "Insane"]:
        boards.append((f"gen {diff}", diff, generate_level(diff, seed=900), 0))
    boards.append(("Classic board", "Classic", classic_level(seed=1), 0))

    for label, diff, level, index in boards:
        g.difficulty = diff
        g.classic = diff == "Classic"
        g._load_level(level, index=index)
        g.hint = None
        g.preview_dest = None
        g.solution = []
        g._bake_board()
        g.draw()

        board_frame = Frame(g._board_surface)
        screen_frame = Frame(g.screen)
        check_frame(
            label,
            board_frame,
            g.cell_px,
            level,
            screen_frame,
            g.board_rect,
            g,
            pulse=diff != "Classic",
        )

    # --- previews: real renderer -> PNG -> assertions on the PNG --------- #
    print()
    print("== saved previews (verified from the PNG files) ==")
    for path, diff, index in PREVIEWS:
        level = default_levels(diff)[index]
        g.difficulty = diff
        g.classic = False
        g._load_level(level, index=index)
        g.hint = None
        g.preview_dest = None
        g.solution = []
        g._bake_board()
        g.draw()
        pygame.image.save(g.screen, path)

        image = pygame.image.load(path).convert()
        if image.get_size() != g.screen.get_size():
            FAILS.append(
                f"preview {path}: size {image.get_size()} != window "
                f"{g.screen.get_size()}"
            )
            continue
        board_frame = Frame(image.subsurface(g.board_rect).copy())
        check_frame(
            f"{os.path.basename(path)}",
            board_frame,
            g.cell_px,
            level,
            Frame(image),
            g.board_rect,
            g,
            pulse=False,
        )
        print(f"  saved {os.path.abspath(path)}")

    # A real classic frame, including the chip on the centrepiece.
    g._start_classic_game(seed=1)
    g.hint = None
    g.preview_dest = None
    g.solution = []
    g.draw()
    path = "preview_classic.png"
    pygame.image.save(g.screen, path)
    image = pygame.image.load(path).convert()
    if image.get_size() != g.screen.get_size():
        FAILS.append(
            f"preview {path}: size {image.get_size()} != window {g.screen.get_size()}"
        )
    else:
        board_frame = Frame(image.subsurface(g.board_rect).copy())
        check_frame(
            os.path.basename(path),
            board_frame,
            g.cell_px,
            g.engine.level,
            Frame(image),
            g.board_rect,
            g,
            pulse=True,
            overlay_cells={(7, 7), (8, 7), (7, 8), (8, 8)},
        )
        print(f"  saved {os.path.abspath(path)}")

    print()
    if FAILS:
        print(f"{len(FAILS)} FAILURE(S):")
        for line in FAILS:
            print("  -", line)
        return 1
    print("ALL PIXEL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
