"""Conservative terrain-aware route planning for a *simulation*.

Coordinates and heights are metres. Heights share the DEM's vertical datum.
No operational airspace or aircraft performance is inferred from this module.
"""

from __future__ import annotations

import csv
import heapq
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence


Point = tuple[float, float, float]
Cell = tuple[int, int]
State = tuple[int, int, int]


@dataclass(frozen=True)
class Limits:
    min_agl_m: float
    max_agl_m: float
    max_altitude_m: float
    altitude_step_m: float = 25.0
    max_route_m: float | None = None
    max_climb_gradient: float | None = None
    max_descent_gradient: float | None = None

    def __post_init__(self) -> None:
        values = (self.min_agl_m, self.max_agl_m, self.max_altitude_m,
                  self.altitude_step_m, self.max_route_m,
                  self.max_climb_gradient, self.max_descent_gradient)
        if any(v is not None and not math.isfinite(v) for v in values):
            raise ValueError("Limits must be finite")
        if not (0 < self.min_agl_m <= self.max_agl_m):
            raise ValueError("Require 0 < min_agl_m <= max_agl_m")
        if self.altitude_step_m <= 0 or self.max_altitude_m <= 0:
            raise ValueError("Altitude step and ceiling must be positive")
        for value in (self.max_route_m, self.max_climb_gradient, self.max_descent_gradient):
            if value is not None and value <= 0:
                raise ValueError("Optional limits must be positive")


@dataclass(frozen=True)
class Grid:
    elevation_m: Sequence[Sequence[float | None]]
    x_m: Sequence[Sequence[float]]
    y_m: Sequence[Sequence[float]]
    minimum_m: Sequence[Sequence[float]] | None = None

    def __post_init__(self) -> None:
        rows = len(self.elevation_m)
        cols = len(self.elevation_m[0]) if rows else 0
        if not rows or not cols:
            raise ValueError("Empty terrain grid")
        if any(len(part) != rows for part in (self.x_m, self.y_m)):
            raise ValueError("Grid shape mismatch")
        if any(len(row) != cols for part in (self.elevation_m, self.x_m, self.y_m) for row in part):
            raise ValueError("Grid shape mismatch")

    @property
    def shape(self) -> tuple[int, int]:
        return len(self.elevation_m), len(self.elevation_m[0])

    def point(self, row: int, col: int, altitude: float) -> Point:
        return self.x_m[row][col], self.y_m[row][col], altitude

    def nearest(self, x: float, y: float) -> Cell:
        if not math.isfinite(x) or not math.isfinite(y):
            raise ValueError("Non-finite endpoint")
        return min(((r, c) for r in range(self.shape[0]) for c in range(self.shape[1])),
                   key=lambda rc: math.hypot(self.x_m[rc[0]][rc[1]] - x,
                                             self.y_m[rc[0]][rc[1]] - y))


@dataclass(frozen=True)
class Route:
    points: tuple[Point, ...]
    length_m: float
    expanded: int
    algorithm: str


def _distance(a: Point, b: Point) -> float:
    return math.dist(a, b)


def _valid_cell(grid: Grid, cell: Cell, z: float, limits: Limits) -> bool:
    terrain = grid.elevation_m[cell[0]][cell[1]]
    minimum = terrain if grid.minimum_m is None else grid.minimum_m[cell[0]][cell[1]]
    return (terrain is not None and math.isfinite(terrain)
            and terrain + limits.min_agl_m <= z <= minimum + limits.max_agl_m
            and z <= limits.max_altitude_m)


def _valid_edge(grid: Grid, a: State, b: State, levels: Sequence[float], limits: Limits) -> bool:
    ar, ac, ai = a
    br, bc, bi = b
    za, zb = levels[ai], levels[bi]
    xy = math.hypot(grid.x_m[br][bc] - grid.x_m[ar][ac],
                    grid.y_m[br][bc] - grid.y_m[ar][ac])
    if xy <= 0:
        return False
    slope = (zb - za) / xy
    if slope > 0 and limits.max_climb_gradient is not None and slope > limits.max_climb_gradient:
        return False
    if slope < 0 and limits.max_descent_gradient is not None and -slope > limits.max_descent_gradient:
        return False
    # A diagonal touches two additional coarse cells. Test both conservatively.
    cells = [(ar, ac), (br, bc)]
    if ar != br and ac != bc:
        cells.extend(((ar, bc), (br, ac)))
    low_z, high_z = min(za, zb), max(za, zb)
    for cell in cells:
        terrain = grid.elevation_m[cell[0]][cell[1]]
        if terrain is None or not math.isfinite(terrain):
            return False
        minimum = terrain if grid.minimum_m is None else grid.minimum_m[cell[0]][cell[1]]
        if low_z < terrain + limits.min_agl_m or high_z > minimum + limits.max_agl_m:
            return False
    return True


def plan(grid: Grid, start: Cell, goal: Cell, limits: Limits, *, algorithm: str = "astar",
         max_expanded: int = 2_000_000) -> Route:
    """Find the shortest 3D polyline on this discretised grid.

    The A* heuristic is straight-line 3D distance, hence admissible. Dijkstra
    runs on the same graph with a zero heuristic for comparison.
    """
    if algorithm not in ("astar", "dijkstra"):
        raise ValueError("algorithm must be astar or dijkstra")
    rows, cols = grid.shape
    for r, c in (start, goal):
        if not (0 <= r < rows and 0 <= c < cols):
            raise ValueError("Endpoint outside grid")
    known = [v for row in grid.elevation_m for v in row if v is not None and math.isfinite(v)]
    if not known:
        raise ValueError("No valid terrain")
    floor = math.floor((min(known) + limits.min_agl_m) / limits.altitude_step_m) * limits.altitude_step_m
    levels = [floor + i * limits.altitude_step_m
              for i in range(math.floor((limits.max_altitude_m - floor) / limits.altitude_step_m) + 1)]
    if not levels:
        raise ValueError("Ceiling below terrain")
    starts = [(start[0], start[1], i) for i, z in enumerate(levels) if _valid_cell(grid, start, z, limits)]
    goals = {(goal[0], goal[1], i) for i, z in enumerate(levels) if _valid_cell(grid, goal, z, limits)}
    if not starts or not goals:
        raise ValueError("Endpoint has no permitted altitude")
    gx, gy = grid.x_m[goal[0]][goal[1]], grid.y_m[goal[0]][goal[1]]

    def heuristic(s: State) -> float:
        if algorithm == "dijkstra":
            return 0.0
        xy = math.hypot(grid.x_m[s[0]][s[1]] - gx, grid.y_m[s[0]][s[1]] - gy)
        dz = min(abs(levels[s[2]] - levels[g[2]]) for g in goals)
        return math.hypot(xy, dz)

    frontier: list[tuple[float, float, State]] = []
    cost: dict[State, float] = {}
    parent: dict[State, State | None] = {}
    for state in starts:
        cost[state] = 0.0
        parent[state] = None
        heapq.heappush(frontier, (heuristic(state), 0.0, state))
    expanded = 0
    while frontier:
        _, current_cost, state = heapq.heappop(frontier)
        if current_cost > cost[state] + 1e-9:
            continue
        expanded += 1
        if expanded > max_expanded:
            raise RuntimeError("Search limit exceeded; use a coarser grid or tighter altitude bounds")
        if state in goals:
            chain = []
            node: State | None = state
            while node is not None:
                chain.append(grid.point(node[0], node[1], levels[node[2]]))
                node = parent[node]
            chain.reverse()
            route = Route(tuple(chain), current_cost, expanded, algorithm)
            validate(grid, route, limits)
            return route
        r, c, k = state
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == dc == 0:
                    continue
                nr, nc = r + dr, c + dc
                if not (0 <= nr < rows and 0 <= nc < cols):
                    continue
                for nk in range(max(0, k - 1), min(len(levels), k + 2)):
                    nxt = (nr, nc, nk)
                    if not _valid_cell(grid, (nr, nc), levels[nk], limits):
                        continue
                    if not _valid_edge(grid, state, nxt, levels, limits):
                        continue
                    candidate = current_cost + _distance(grid.point(r, c, levels[k]),
                                                         grid.point(nr, nc, levels[nk]))
                    if limits.max_route_m is not None and candidate > limits.max_route_m:
                        continue
                    if candidate + 1e-9 < cost.get(nxt, math.inf):
                        cost[nxt] = candidate
                        parent[nxt] = state
                        heapq.heappush(frontier, (candidate + heuristic(nxt), candidate, nxt))
    raise ValueError("No route satisfies the configured constraints")


def validate(grid: Grid, route: Route, limits: Limits,
             sample_terrain: Callable[[float, float], float | None] | None = None,
             sample_spacing_m: float = 15.0) -> None:
    """Check route geometry independently; optional sampler checks the original DEM."""
    if not route.points or sample_spacing_m <= 0:
        raise ValueError("Empty route or invalid sample spacing")
    length = 0.0
    for i, point in enumerate(route.points):
        if not all(math.isfinite(v) for v in point):
            raise ValueError("Non-finite route point")
        if point[2] > limits.max_altitude_m:
            raise ValueError("Altitude ceiling exceeded")
        if i == 0:
            continue
        a = route.points[i - 1]
        b = point
        length += _distance(a, b)
        xy = math.hypot(b[0] - a[0], b[1] - a[1])
        if xy <= 0:
            raise ValueError("Zero horizontal segment")
        gradient = (b[2] - a[2]) / xy
        if gradient > 0 and limits.max_climb_gradient is not None and gradient > limits.max_climb_gradient + 1e-9:
            raise ValueError("Climb limit exceeded")
        if gradient < 0 and limits.max_descent_gradient is not None and -gradient > limits.max_descent_gradient + 1e-9:
            raise ValueError("Descent limit exceeded")
        if sample_terrain is not None:
            for j in range(math.ceil(xy / sample_spacing_m) + 1):
                t = j / max(1, math.ceil(xy / sample_spacing_m))
                x, y, z = (a[d] + t * (b[d] - a[d]) for d in range(3))
                terrain = sample_terrain(x, y)
                if terrain is None or not math.isfinite(terrain):
                    raise ValueError("Missing DEM data along route")
                if not terrain + limits.min_agl_m <= z <= terrain + limits.max_agl_m:
                    raise ValueError("Terrain clearance or AGL ceiling violated")
    if limits.max_route_m is not None and length > limits.max_route_m + 1e-9:
        raise ValueError("Route length limit exceeded")
    if not math.isclose(length, route.length_m, abs_tol=1e-5):
        raise ValueError("Route length metadata differs from geometry")


def write_csv(route: Route, path: str | Path) -> None:
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("x_m", "y_m", "z_m"))
        writer.writerows(route.points)
