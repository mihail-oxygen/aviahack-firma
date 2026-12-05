"""CLI adapter for a Copernicus GeoTIFF. Requires rasterio and pyproj."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from routing import Grid, Limits, plan, validate, write_csv


def load_dem(path: Path, stride: int):
    import rasterio
    import numpy as np
    from rasterio.enums import Resampling
    from rasterio.transform import xy
    from pyproj import CRS, Transformer

    if stride < 1:
        raise ValueError("stride must be positive")
    source = rasterio.open(path)
    if source.crs is None:
        source.close()
        raise ValueError("DEM has no horizontal CRS")
    height = math.ceil(source.height / stride)
    width = math.ceil(source.width / stride)
    # Maximum per coarse cell prevents the search from overlooking ridges.
    native = source.read(1, masked=True)
    filled = native.astype(float).filled(np.nan)
    padded = np.pad(filled, ((0, height * stride-source.height),
                             (0, width * stride-source.width)), constant_values=np.nan)
    blocks = padded.reshape(height, stride, width, stride)
    data = np.ma.masked_invalid(np.max(blocks, axis=(1, 3)))
    minimum = np.min(blocks, axis=(1, 3)).tolist()
    transform = source.transform * source.transform.scale(stride, stride)
    cx, cy = source.transform * (source.width / 2, source.height / 2)
    to_geo = Transformer.from_crs(source.crs, CRS.from_epsg(4326), always_xy=True)
    lon0, lat0 = to_geo.transform(cx, cy)
    aeqd = CRS.from_proj4(f"+proj=aeqd +lat_0={lat0} +lon_0={lon0} +datum=WGS84 +units=m +no_defs")
    to_local = Transformer.from_crs(source.crs, aeqd, always_xy=True)
    from_geo = Transformer.from_crs(CRS.from_epsg(4326), aeqd, always_xy=True)
    from_local = Transformer.from_crs(aeqd, source.crs, always_xy=True)

    elev, xs, ys = [], [], []
    for r in range(height):
        er, xr, yr = [], [], []
        for c in range(width):
            px, py = xy(transform, r, c)
            x, y = to_local.transform(px, py)
            value = data[r, c]
            masked = bool(data.mask[r, c]) if hasattr(data.mask, "__getitem__") else bool(data.mask)
            er.append(None if masked else float(value))
            xr.append(x)
            yr.append(y)
        elev.append(er)
        xs.append(xr)
        ys.append(yr)

    def terrain(x: float, y: float) -> float | None:
        px, py = from_local.transform(x, y)
        row, col = source.index(px, py)
        if not (0 <= row < source.height and 0 <= col < source.width):
            return None
        try:
            value = native[row, col]
        except (StopIteration, IndexError):
            return None
        if getattr(value, "mask", False):
            return None
        result = float(value)
        return result if math.isfinite(result) and (source.nodata is None or result != source.nodata) else None

    return source, Grid(elev, xs, ys, minimum), from_geo, terrain, aeqd


def main() -> None:
    parser = argparse.ArgumentParser(description="Terrain-aware A* route for simulation")
    parser.add_argument("dem", type=Path)
    parser.add_argument("--start", type=float, nargs=2, metavar=("LAT", "LON"), required=True)
    parser.add_argument("--goal", type=float, nargs=2, metavar=("LAT", "LON"), required=True)
    parser.add_argument("--min-agl-m", type=float, required=True)
    parser.add_argument("--max-agl-m", type=float, required=True)
    parser.add_argument("--max-altitude-m", type=float, required=True)
    parser.add_argument("--altitude-step-m", type=float, default=25.0)
    parser.add_argument("--max-route-m", type=float)
    parser.add_argument("--max-climb-gradient", type=float)
    parser.add_argument("--max-descent-gradient", type=float)
    parser.add_argument("--stride", type=int, default=10)
    parser.add_argument("--algorithm", choices=("astar", "dijkstra"), default="astar")
    parser.add_argument("--output", type=Path, default=Path("route.csv"))
    args = parser.parse_args()
    limits = Limits(args.min_agl_m, args.max_agl_m, args.max_altitude_m,
                    args.altitude_step_m, args.max_route_m,
                    args.max_climb_gradient, args.max_descent_gradient)
    source, grid, from_geo, terrain, aeqd = load_dem(args.dem, args.stride)
    try:
        sx, sy = from_geo.transform(args.start[1], args.start[0])
        gx, gy = from_geo.transform(args.goal[1], args.goal[0])
        start, goal = grid.nearest(sx, sy), grid.nearest(gx, gy)
        for name, (x, y), cell in (("start", (sx, sy), start), ("goal", (gx, gy), goal)):
            distance = math.hypot(grid.x_m[cell[0]][cell[1]] - x,
                                  grid.y_m[cell[0]][cell[1]] - y)
            if distance > 1.5 * math.hypot(grid.x_m[0][min(1, grid.shape[1]-1)] - grid.x_m[0][0],
                                           grid.y_m[min(1, grid.shape[0]-1)][0] - grid.y_m[0][0]):
                raise ValueError(f"{name} is outside or too far from the DEM grid")
        route = plan(grid, start, goal, limits, algorithm=args.algorithm)
        validate(grid, route, limits, terrain)
        write_csv(route, args.output)
        print(json.dumps({"output": str(args.output), "algorithm": route.algorithm,
                          "length_m": route.length_m, "expanded": route.expanded,
                          "waypoints": len(route.points), "start_cell": start,
                          "goal_cell": goal, "local_crs": aeqd.to_proj4()}, ensure_ascii=False))
    finally:
        source.close()


if __name__ == "__main__":
    main()
