"""Draw a route and an animated position marker over a local Copernicus DEM.

Waypoints are latitude,longitude pairs in EPSG:4326. The animation shows
movement on a map; it is not a flight plan or a terrain-clearance check.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.ticker import FormatStrFormatter
import numpy as np
from PIL import Image
import rasterio
from rasterio.enums import Resampling


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DEM = PROJECT_ROOT / "data/terrain/raw/Copernicus_DSM_COG_10_N65_00_E130_00_DEM.tif"
DEFAULT_OUTPUT = PROJECT_ROOT / "data/terrain/visualizations"
DEMO_WAYPOINTS = ((65.12, 130.12), (65.86, 130.86))
DEMO_COMPARISON_WAYPOINTS = ((65.12, 130.12), (65.48, 130.10),
                             (65.82, 130.18), (65.86, 130.86))
COLORS = ("#355f45", "#65834f", "#a4a46d", "#c5ad84", "#a7927c", "#e4ddd0")
IVORY = "#FAFEE8"
ORANGE = "#FF910F"
VERTICAL_EXAGGERATION = 1.0
BACKGROUND = "#E6EFF2"
INK = "#213841"
GRID_COLOR = "#83999F"
UI_ACCENT = "#39737D"
COMPARISON_COLOR = "#39737D"
ZONE_COLOR = "#587681"
SIMULATED_CLEARANCE_M = 3000.0
DEMO_ZONE_RADIUS_M = 7000.0


def parse_waypoint(value: str) -> tuple[float, float]:
    try:
        latitude, longitude = (float(part.strip()) for part in value.split(","))
    except (ValueError, TypeError) as exc:
        raise argparse.ArgumentTypeError("Use latitude,longitude, e.g. 65.12,130.12") from exc
    if not (math.isfinite(latitude) and math.isfinite(longitude)):
        raise argparse.ArgumentTypeError("Waypoint coordinates must be finite")
    return latitude, longitude


def route_samples(waypoints: list[tuple[float, float]], count: int = 121):
    coordinates = np.asarray(waypoints, dtype=float)
    latitudes, longitudes = coordinates[:, 0], coordinates[:, 1]
    mean_latitude = float(np.mean(latitudes))
    east_km = np.diff(longitudes) * 111.32 * np.cos(np.deg2rad(mean_latitude))
    north_km = np.diff(latitudes) * 111.32
    segment_km = np.hypot(east_km, north_km)
    if np.any(segment_km <= 0):
        raise ValueError("Consecutive waypoints must differ")
    waypoint_distance = np.r_[0.0, np.cumsum(segment_km)]
    distance = np.linspace(0.0, waypoint_distance[-1], count)
    return distance, np.interp(distance, waypoint_distance, longitudes), np.interp(distance, waypoint_distance, latitudes)


def make_hillshade(elevation: np.ndarray, dx_m: float, dy_m: float) -> np.ndarray:
    # Row numbers increase southward, so reverse that gradient to get northward slope.
    south_slope, east_slope = np.gradient(elevation, dy_m, dx_m)
    north_slope = -south_slope
    normal_length = np.sqrt(east_slope**2 + north_slope**2 + 1.0)
    azimuth, altitude = np.deg2rad(315.0), np.deg2rad(45.0)
    sun_east = np.sin(azimuth) * np.cos(altitude)
    sun_north = np.cos(azimuth) * np.cos(altitude)
    sun_up = np.sin(altitude)
    return np.clip((-east_slope * sun_east - north_slope * sun_north + sun_up) / normal_length, 0, 1)


def draw(dem_path: Path, output_dir: Path, waypoints: list[tuple[float, float]], frames: int, demo: bool) -> tuple[Path, Path]:
    if frames < 2:
        raise ValueError("--frames must be at least 2")
    if not dem_path.is_file():
        raise FileNotFoundError(dem_path)

    with rasterio.open(dem_path) as dataset:
        if dataset.crs is None or dataset.crs.to_epsg() != 4326:
            raise ValueError("The DEM must have EPSG:4326 coordinates")
        bounds = dataset.bounds
        for latitude, longitude in waypoints:
            if not (bounds.bottom <= latitude < bounds.top and bounds.left <= longitude < bounds.right):
                raise ValueError(f"Waypoint {latitude},{longitude} is outside DEM bounds {bounds}")
        distance, longitudes, latitudes = route_samples(waypoints)
        heights = np.array([sample[0] for sample in dataset.sample(zip(longitudes, latitudes))], dtype=float)
        if not np.all(np.isfinite(heights)):
            raise ValueError("Route crosses invalid elevation pixels")
        # Average resampling keeps the figure and GIF reasonably sized while using the real DEM.
        out_height = min(dataset.height, 1800)
        out_width = min(dataset.width, 900)
        elevation = dataset.read(1, out_shape=(out_height, out_width), resampling=Resampling.average).astype(float)
        if not np.all(np.isfinite(elevation)):
            raise ValueError("DEM contains invalid elevation pixels")
        native_elevation = dataset.read(1, masked=True)
        if native_elevation.count() != dataset.width * dataset.height:
            raise ValueError("DEM contains masked elevation pixels")
        elevation_min = float(native_elevation.min())
        elevation_max = float(native_elevation.max())

    mean_latitude = (bounds.bottom + bounds.top) / 2
    dx_m = (bounds.right - bounds.left) * 111_320 * np.cos(np.deg2rad(mean_latitude)) / out_width
    dy_m = (bounds.top - bounds.bottom) * 111_320 / out_height
    shade = make_hillshade(elevation, dx_m, dy_m)
    cmap = LinearSegmentedColormap.from_list("terrain_elevation", COLORS)
    norm = Normalize(elevation_min, elevation_max)
    rgb = np.clip(cmap(norm(elevation))[..., :3] * (0.53 + 0.62 * shade[..., None]), 0, 1)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    figure = plt.figure(figsize=(10.5, 12), facecolor="#101b22")
    map_axis = figure.add_axes((0.08, 0.13, 0.56, 0.76), facecolor="#101b22")
    map_axis.imshow(rgb, extent=(bounds.left, bounds.right, bounds.bottom, bounds.top), origin="upper")
    map_axis.set_aspect(1 / np.cos(np.deg2rad(mean_latitude)))
    map_axis.set_xlim(bounds.left, bounds.right)
    map_axis.set_ylim(bounds.bottom, bounds.top)
    map_axis.xaxis.set_major_formatter(FormatStrFormatter("%.1f°E"))
    map_axis.yaxis.set_major_formatter(FormatStrFormatter("%.1f°N"))
    map_axis.set_xticks(np.arange(130.0, 131.01, 0.2))
    map_axis.set_yticks(np.arange(65.0, 66.01, 0.2))
    map_axis.tick_params(colors="#e8ece8", length=0, pad=7, labelsize=9)
    map_axis.grid(color="white", alpha=0.15, linewidth=0.6)
    for spine in map_axis.spines.values():
        spine.set_color("#9aada9")
    map_axis.plot(longitudes, latitudes, color="#15232a", linewidth=5, zorder=3)
    map_axis.plot(longitudes, latitudes, color="#f6f0df", linewidth=2.2, linestyle="--", zorder=4)
    progress_line, = map_axis.plot([], [], color="#faad4d", linewidth=3.5, zorder=5)
    marker, = map_axis.plot([], [], marker="o", markersize=13, markerfacecolor="#faad4d",
                            markeredgecolor="#ffffff", markeredgewidth=2, linestyle="None", zorder=7)
    map_axis.scatter([longitudes[0], longitudes[-1]], [latitudes[0], latitudes[-1]],
                     s=70, facecolor="#fff9e8", edgecolor="#15232a", linewidth=1.5, zorder=6)
    map_axis.annotate("A", (longitudes[0], latitudes[0]), xytext=(8, -15), textcoords="offset points",
                      color="white", fontweight="bold", zorder=8)
    map_axis.annotate("B", (longitudes[-1], latitudes[-1]), xytext=(8, 8), textcoords="offset points",
                      color="white", fontweight="bold", zorder=8)

    figure.text(0.08, 0.945, "МАРШРУТ НА РЕАЛЬНОМ РЕЛЬЕФЕ", color="#f2f2eb", size=19, weight="bold")
    figure.text(0.08, 0.916, "Copernicus DEM · 65–66° с. ш., 130–131° в. д.", color="#b9cbc6", size=11)
    figure.text(0.71, 0.865, "ВЫСОТА", color="#f2f2eb", size=11, weight="bold")
    colorbar_axis = figure.add_axes((0.72, 0.58, 0.035, 0.25))
    mappable = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    colorbar = figure.colorbar(mappable, cax=colorbar_axis)
    colorbar.set_label("метры", color="#e8ece8")
    colorbar.ax.tick_params(colors="#e8ece8")
    colorbar.outline.set_edgecolor("#9aada9")
    info = figure.text(0.71, 0.49, "", color="#f2f2eb", size=11, linespacing=1.6)
    figure.text(0.71, 0.39, "A → B: линия по карте\nВысота: поверхность DEM",
                color="#b9cbc6", size=9, linespacing=1.5)
    if demo:
        figure.text(0.71, 0.32, "Демонстрационный маршрут", color="#faad4d", size=9)

    profile_axis = figure.add_axes((0.12, 0.045, 0.77, 0.11), facecolor="#17252e")
    profile_axis.plot(distance, heights, color="#f6d590", linewidth=2)
    profile_axis.fill_between(distance, heights, np.min(heights) - 30, color="#dca857", alpha=0.2)
    profile_marker, = profile_axis.plot([], [], "o", color="#faad4d", markeredgecolor="white", markersize=8)
    profile_axis.set_xlim(distance[0], distance[-1])
    profile_axis.set_ylim(np.min(heights) - 30, np.max(heights) + 35)
    profile_axis.set_xlabel("Длина маршрута, км", color="#e8ece8")
    profile_axis.set_ylabel("Высота, м", color="#e8ece8")
    profile_axis.tick_params(colors="#b9cbc6", labelsize=8)
    for spine in profile_axis.spines.values():
        spine.set_color("#728681")

    def update(position: int) -> None:
        progress_line.set_data(longitudes[:position + 1], latitudes[:position + 1])
        marker.set_data([longitudes[position]], [latitudes[position]])
        profile_marker.set_data([distance[position]], [heights[position]])
        info.set_text(f"Пройдено: {distance[position]:.1f} км\nВысота DEM: {heights[position]:.0f} м")

    output_dir.mkdir(parents=True, exist_ok=True)
    png_path = output_dir / "terrain_route.png"
    gif_path = output_dir / "terrain_route.gif"
    update(len(distance) - 1)
    figure.savefig(png_path, dpi=145, facecolor=figure.get_facecolor())

    image_frames = []
    for position in np.linspace(0, len(distance) - 1, frames, dtype=int):
        update(int(position))
        figure.canvas.draw()
        rgba = np.asarray(figure.canvas.buffer_rgba()).copy()
        image_frames.append(Image.fromarray(rgba).convert("RGB").resize((840, 960), Image.Resampling.LANCZOS).quantize(colors=128))
    image_frames[0].save(gif_path, save_all=True, append_images=image_frames[1:], duration=180,
                         loop=0, disposal=2, optimize=True)
    plt.close(figure)
    return png_path, gif_path


def load_trajectory_csv(path: Path) -> np.ndarray:
    """Read model positions in metres: x_m, y_m, absolute z_m."""
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        required = {"x_m", "y_m", "z_m"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError("Trajectory CSV needs x_m,y_m,z_m columns")
        positions = []
        for row in reader:
            try:
                positions.append([float(row[name]) for name in ("x_m", "y_m", "z_m")])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid XYZ values on CSV line {reader.line_num}") from exc
    result = np.asarray(positions, dtype=float)
    if result.shape[0] < 2 or not np.all(np.isfinite(result)):
        raise ValueError("Trajectory needs at least two finite XYZ positions")
    return result


def resample_local_path(points: np.ndarray, count: int = 121) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate a local metric XY or XYZ polyline by horizontal distance."""
    segment_m = np.linalg.norm(np.diff(points[:, :2], axis=0), axis=1)
    if np.any(segment_m <= 0):
        raise ValueError("Consecutive trajectory positions need different X/Y coordinates")
    cumulative = np.r_[0.0, np.cumsum(segment_m)]
    distance_m = np.linspace(0.0, cumulative[-1], count)
    sampled = np.column_stack([np.interp(distance_m, cumulative, points[:, axis])
                               for axis in range(points.shape[1])])
    return distance_m, sampled


def dashed_polydata(pv, points: np.ndarray, dash_edges: int, gap_edges: int):
    """Use separate line cells so a route is genuinely dashed in 3D."""
    edges = [index for index in range(len(points) - 1)
             if index % (dash_edges + gap_edges) < dash_edges]
    cells = np.asarray([[2, index, index + 1] for index in edges], dtype=np.int64)
    return pv.PolyData(points, lines=cells.ravel())


def distance_inside_zone(east_m: np.ndarray, north_m: np.ndarray,
                         zone_east_m: float, zone_north_m: float, radius_m: float) -> float:
    """Approximate horizontal distance in a synthetic circular map region."""
    segment_m = np.hypot(np.diff(east_m), np.diff(north_m))
    midpoint_east = (east_m[:-1] + east_m[1:]) / 2
    midpoint_north = (north_m[:-1] + north_m[1:]) / 2
    inside = np.hypot(midpoint_east - zone_east_m, midpoint_north - zone_north_m) < radius_m
    return float(np.sum(segment_m[inside]))


def create_interactive_plotter(dem_path: Path, waypoints: list[tuple[float, float]] | None = None,
                               off_screen: bool = False, vertical_exaggeration: float = 1.0,
                               trajectory_csv: Path | None = None, trajectory_crs: str | None = None,
                               comparison_csv: Path | None = None, comparison_crs: str | None = None):
    """Prepare a PyVista window; return it so the caller can show or inspect it."""
    from pyproj import CRS, Transformer
    import pyvista as pv

    if not math.isfinite(vertical_exaggeration) or vertical_exaggeration <= 0:
        raise ValueError("Vertical exaggeration must be a positive finite number")
    if trajectory_csv is not None and waypoints is not None:
        raise ValueError("Choose either geographic waypoints or a trajectory CSV")
    if trajectory_crs is not None and trajectory_csv is None:
        raise ValueError("--trajectory-crs requires --trajectory-csv")
    if comparison_crs is not None and comparison_csv is None:
        raise ValueError("--comparison-crs requires --comparison-csv")

    def format_position(lat: float, lon: float) -> str:
        return (f"{abs(lat):.5f}°{'N' if lat >= 0 else 'S'}, "
                f"{abs(lon):.5f}°{'E' if lon >= 0 else 'W'}")

    if not dem_path.is_file():
        raise FileNotFoundError(dem_path)
    with rasterio.open(dem_path) as dataset:
        if dataset.crs is None:
            raise ValueError("The GeoTIFF needs a coordinate reference system")
        band_unit = dataset.units[0]
        if band_unit and band_unit.lower() not in {"m", "meter", "metre", "meters", "metres"}:
            raise ValueError(f"DEM elevation must be in metres; found {band_unit!r}")
        source_crs = CRS.from_user_input(dataset.crs)
        to_geo = Transformer.from_crs(source_crs, "EPSG:4326", always_xy=True)
        from_geo = Transformer.from_crs("EPSG:4326", source_crs, always_xy=True)
        center_x, center_y = dataset.transform * (dataset.width / 2, dataset.height / 2)
        center_lon, center_lat = to_geo.transform(center_x, center_y)
        local_crs = CRS.from_proj4(
            f"+proj=aeqd +lat_0={center_lat} +lon_0={center_lon} +datum=WGS84 +units=m +no_defs"
        )
        to_local = Transformer.from_crs(source_crs, local_crs, always_xy=True)
        geo_to_local = Transformer.from_crs("EPSG:4326", local_crs, always_xy=True)
        local_to_geo = Transformer.from_crs(local_crs, "EPSG:4326", always_xy=True)
        local_to_source = Transformer.from_crs(local_crs, source_crs, always_xy=True)
        if any(abs(axis.unit_conversion_factor - 1.0) > 1e-12 for axis in local_crs.axis_info[:2]):
            raise ValueError("The local X/Y projection must use metres")

        scale = max(dataset.height / 600, dataset.width / 600, 1)
        rows = max(2, round(dataset.height / scale))
        cols = max(2, round(dataset.width / scale))
        raster = dataset.read(1, out_shape=(rows, cols), masked=True, resampling=Resampling.bilinear)
        values = np.asarray(np.ma.filled(raster.astype(float), np.nan))
        valid = np.isfinite(values)
        if not np.any(valid):
            raise ValueError("The GeoTIFF has no valid elevation pixels")
        safe_values = np.where(valid, values, np.median(values[valid]))
        scaled_transform = dataset.transform * dataset.transform.scale(dataset.width / cols, dataset.height / rows)
        pixel_columns, pixel_rows = np.meshgrid(np.arange(cols) + 0.5, np.arange(rows) + 0.5)
        source_x, source_y = scaled_transform * (pixel_columns, pixel_rows)
        east, north = to_local.transform(source_x, source_y)
        longitude, latitude = to_geo.transform(source_x, source_y)

        def sample_geo(lons, lats):
            lons = np.asarray(lons, dtype=float)
            lats = np.asarray(lats, dtype=float)
            xs, ys = from_geo.transform(lons, lats)
            pixel_x, pixel_y = (~dataset.transform) * (xs, ys)
            inside = ((pixel_x >= 0) & (pixel_x < dataset.width) &
                      (pixel_y >= 0) & (pixel_y < dataset.height))
            samples = np.ma.concatenate([np.ma.atleast_1d(value) for value in
                                         dataset.sample(zip(np.ravel(xs), np.ravel(ys)), masked=True)])
            heights = np.asarray(np.ma.filled(samples.astype(float), np.nan))
            heights[~np.ravel(inside)] = np.nan
            return heights.reshape(lons.shape)

        def sample_local(x_m, y_m):
            lons, lats = local_to_geo.transform(x_m, y_m)
            return sample_geo(lons, lats)

        def model_path(path: Path, crs_name: str | None) -> tuple[np.ndarray, np.ndarray]:
            control_points = load_trajectory_csv(path)
            if crs_name is not None:
                model_crs = CRS.from_user_input(crs_name)
                if not model_crs.is_projected or any(
                    abs(axis.unit_conversion_factor - 1.0) > 1e-12 for axis in model_crs.axis_info[:2]
                ):
                    raise ValueError("Trajectory CRS must be projected with metre X/Y units")
                model_to_local = Transformer.from_crs(model_crs, local_crs, always_xy=True)
                model_x, model_y = model_to_local.transform(control_points[:, 0], control_points[:, 1])
                control_points[:, 0] = model_x
                control_points[:, 1] = model_y
            return resample_local_path(control_points)

        if trajectory_csv is not None:
            distance_m, sampled_path = model_path(trajectory_csv, trajectory_crs)
            route_east, route_north, marker_altitude = sampled_path.T
        else:
            if waypoints is None:
                if dem_path.resolve() == DEFAULT_DEM.resolve():
                    waypoints = list(DEMO_WAYPOINTS)
                else:
                    start = dataset.transform * (dataset.width * 0.15, dataset.height * 0.85)
                    end = dataset.transform * (dataset.width * 0.85, dataset.height * 0.15)
                    start_lon, start_lat = to_geo.transform(*start)
                    end_lon, end_lat = to_geo.transform(*end)
                    waypoints = [(start_lat, start_lon), (end_lat, end_lon)]
            if len(waypoints) < 2:
                raise ValueError("The route needs at least two waypoints")
            waypoint_lonlat = np.asarray([(lon, lat) for lat, lon in waypoints], dtype=float)
            waypoint_east, waypoint_north = geo_to_local.transform(waypoint_lonlat[:, 0], waypoint_lonlat[:, 1])
            distance_m, sampled_path = resample_local_path(np.column_stack((waypoint_east, waypoint_north)))
            route_east, route_north = sampled_path.T
        route_elevation = sample_local(route_east, route_north)
        if not np.all(np.isfinite(route_elevation)):
            raise ValueError("The route crosses pixels outside the DEM or pixels without elevation")
        if trajectory_csv is None:
            marker_altitude = np.full_like(route_elevation, float(np.max(route_elevation)) + SIMULATED_CLEARANCE_M)
        clearance = marker_altitude - route_elevation
        if not np.all(np.isfinite(marker_altitude)) or np.any(clearance <= 0):
            raise ValueError("Trajectory altitude must remain above the terrain along every segment")
        route_lon, route_lat = local_to_geo.transform(route_east, route_north)

        # This circular region is presentation data, not a radio-coverage calculation.
        if dem_path.resolve() == DEFAULT_DEM.resolve():
            zone_east, zone_north = geo_to_local.transform(130.5, 65.5)
            zone_radius_m = DEMO_ZONE_RADIUS_M
        else:
            zone_east, zone_north = 0.0, 0.0
            zone_radius_m = min(float(np.ptp(east)), float(np.ptp(north))) * 0.15
        primary_zone_m = distance_inside_zone(route_east, route_north,
                                              zone_east, zone_north, zone_radius_m)

        comparison = None
        if comparison_csv is not None:
            comparison_distance, comparison_path = model_path(comparison_csv, comparison_crs)
            comparison_label = "B: model CSV"
        elif dem_path.resolve() == DEFAULT_DEM.resolve():
            control_lonlat = np.asarray([(lon, lat) for lat, lon in DEMO_COMPARISON_WAYPOINTS])
            control_east, control_north = geo_to_local.transform(control_lonlat[:, 0], control_lonlat[:, 1])
            comparison_distance, comparison_path = resample_local_path(
                np.column_stack((control_east, control_north)))
            comparison_label = "B: synthetic around zone"
        if comparison_csv is not None or dem_path.resolve() == DEFAULT_DEM.resolve():
            comparison_east, comparison_north = comparison_path[:, :2].T
            comparison_ground = sample_local(comparison_east, comparison_north)
            if not np.all(np.isfinite(comparison_ground)):
                raise ValueError("Comparison route crosses pixels outside the DEM or without elevation")
            if comparison_csv is None:
                comparison_altitude = np.full_like(comparison_ground,
                                                   float(np.max(comparison_ground)) + SIMULATED_CLEARANCE_M)
            else:
                comparison_altitude = comparison_path[:, 2]
            comparison_clearance = comparison_altitude - comparison_ground
            if not np.all(np.isfinite(comparison_altitude)) or np.any(comparison_clearance <= 0):
                raise ValueError("Comparison altitude must remain above the terrain along every segment")
            comparison = {
                "points": np.column_stack((comparison_east, comparison_north, comparison_altitude)),
                "length_m": float(comparison_distance[-1]),
                "min_clearance_m": float(np.min(comparison_clearance)),
                "zone_m": distance_inside_zone(comparison_east, comparison_north,
                                                zone_east, zone_north, zone_radius_m),
                "label": comparison_label,
            }

        plotter = pv.Plotter(off_screen=off_screen, window_size=(1280, 800))
        plotter.set_background(BACKGROUND)
        grid = pv.StructuredGrid(east, north, safe_values)
        grid["Elevation (m)"] = safe_values.ravel(order="F")
        if not np.all(valid):
            cells_valid = valid[:-1, :-1] & valid[1:, :-1] & valid[:-1, 1:] & valid[1:, 1:]
            grid = grid.hide_cells(np.flatnonzero(~cells_valid.ravel(order="F")))
        plotter.add_mesh(grid, color=IVORY, show_scalar_bar=False, ambient=0.35,
                         diffuse=0.6, specular=0.08, pickable=True, name="terrain")

        # Latitude and longitude lines follow the actual terrain surface.
        grid_offset = max(6.0, float(np.ptp(values[valid])) * 0.006)
        lat_limits = (float(np.min(latitude)), float(np.max(latitude)))
        lon_limits = (float(np.min(longitude)), float(np.max(longitude)))
        grid_label_points = []
        grid_labels = []
        for fixed, varying, is_latitude in (
            *[(value, np.linspace(*lon_limits, 350), True) for value in np.linspace(*lat_limits, 6)[1:-1]],
            *[(value, np.linspace(*lat_limits, 350), False) for value in np.linspace(*lon_limits, 6)[1:-1]],
        ):
            lats = np.full_like(varying, fixed) if is_latitude else varying
            lons = varying if is_latitude else np.full_like(varying, fixed)
            heights = sample_geo(lons, lats)
            line_east, line_north = geo_to_local.transform(lons, lats)
            good = np.isfinite(heights)
            starts = np.flatnonzero(good & ~np.r_[False, good[:-1]])
            ends = np.flatnonzero(good & ~np.r_[good[1:], False])
            for start, end in zip(starts, ends):
                if end <= start:
                    continue
                line_points = np.column_stack((line_east[start:end + 1], line_north[start:end + 1],
                                               heights[start:end + 1] + grid_offset))
                plotter.add_mesh(pv.lines_from_points(line_points), color=GRID_COLOR, opacity=0.6,
                                 line_width=1.2, pickable=False)
            if np.any(good):
                first = int(np.flatnonzero(good)[0])
                grid_label_points.append((line_east[first], line_north[first],
                                          heights[first] + grid_offset))
                hemisphere = ("N" if fixed >= 0 else "S") if is_latitude else ("E" if fixed >= 0 else "W")
                grid_labels.append(f"{abs(fixed):.2f}°{hemisphere}")
        zone_top = max(float(np.max(marker_altitude)),
                       float(np.max(comparison["points"][:, 2])) if comparison is not None else 0.0) + 400.0
        zone_bottom = float(np.min(values[valid])) - 100.0
        zone_cylinder = pv.Cylinder(center=(zone_east, zone_north, (zone_top + zone_bottom) / 2),
                                    direction=(0, 0, 1), radius=zone_radius_m,
                                    height=zone_top - zone_bottom, resolution=64, capping=False)
        zone_actor = plotter.add_mesh(zone_cylinder, color=ZONE_COLOR, opacity=0.11,
                                      lighting=False, pickable=False, name="synthetic_no_signal_zone")
        angle = np.linspace(0, 2 * np.pi, 129)
        ring_east = zone_east + zone_radius_m * np.cos(angle)
        ring_north = zone_north + zone_radius_m * np.sin(angle)
        ring_ground = sample_local(ring_east, ring_north)
        if np.all(np.isfinite(ring_ground)):
            ring_points = np.column_stack((ring_east, ring_north, ring_ground + grid_offset * 2))
            zone_outline = plotter.add_mesh(dashed_polydata(pv, ring_points, 4, 2),
                                            color=ZONE_COLOR, line_width=2,
                                            pickable=False, name="synthetic_zone_boundary")
        else:
            zone_outline = None
    # Route Z is a separate absolute altitude. It never replaces or mutates DEM heights.
    route_points = np.column_stack((route_east, route_north, marker_altitude))
    route_actor = plotter.add_mesh(dashed_polydata(pv, route_points, dash_edges=4, gap_edges=3),
                                   color=ORANGE, line_width=3, pickable=False, name="flight_trajectory")
    radius = max(float(np.ptp(east)), float(np.ptp(north))) * 0.007
    marker = plotter.add_mesh(pv.Sphere(radius=radius), color=ORANGE, pickable=False,
                              name="trajectory_marker")
    marker.position = route_points[0]
    surface_foot = plotter.add_mesh(pv.Sphere(radius=radius * 0.38), color=INK, pickable=False,
                                    name="surface_foot")
    surface_foot.position = (route_east[0], route_north[0], route_elevation[0])

    def guide_points(position: int) -> np.ndarray:
        z_values = np.linspace(route_elevation[position], marker_altitude[position], 9)
        return np.column_stack((np.full_like(z_values, route_east[position]),
                                np.full_like(z_values, route_north[position]), z_values))

    guide_mesh = dashed_polydata(pv, guide_points(0), dash_edges=1, gap_edges=1)
    guide_actor = plotter.add_mesh(guide_mesh, color=INK, line_width=2,
                                   opacity=0.95, pickable=False, name="vertical_clearance")
    route_actors = [route_actor, marker, surface_foot, guide_actor]
    comparison_actor = None
    if comparison is not None:
        comparison_actor = plotter.add_mesh(
            dashed_polydata(pv, comparison["points"], dash_edges=3, gap_edges=3),
            color=COMPARISON_COLOR, line_width=2.5, pickable=False,
            name="comparison_trajectory")
    zone_actors = [actor for actor in (zone_actor, zone_outline) if actor is not None]
    # Actor scaling changes only display; mesh points and HUD elevations stay in metres.
    plotter.set_scale(xscale=1.0, yscale=1.0, zscale=vertical_exaggeration,
                      reset_camera=False, render=False)
    marker.SetScale(1.0, 1.0, 1.0)
    surface_foot.SetScale(1.0, 1.0, 1.0)
    marker.position = (route_east[0], route_north[0], marker_altitude[0] * vertical_exaggeration)
    surface_foot.position = (route_east[0], route_north[0], route_elevation[0] * vertical_exaggeration)
    if grid_label_points:
        label_positions = np.asarray(grid_label_points)
        label_positions[:, 2] *= vertical_exaggeration
        plotter.add_point_labels(label_positions, grid_labels, font_size=11,
                                 text_color=INK, show_points=False, shape_color=BACKGROUND,
                                 shape_opacity=0.75, pickable=False)
    zone_label = plotter.add_point_labels(
        np.array([[zone_east, zone_north, zone_top * vertical_exaggeration]]),
        ["SYNTHETIC CELLULAR NO-SIGNAL ZONE"], font_size=12, text_color=INK,
        show_points=False, shape_color=BACKGROUND, shape_opacity=0.9,
        pickable=False, name="synthetic_zone_label")
    zone_actors.append(zone_label)
    inside_zone = np.hypot(route_east - zone_east, route_north - zone_north) < zone_radius_m
    previous_inside = np.r_[False, inside_zone[:-1]]
    entry_positions = np.flatnonzero(inside_zone & ~previous_inside)
    exit_positions = np.flatnonzero(~inside_zone & previous_inside)
    gnss_loss_start = round((len(route_points) - 1) * 0.72)
    gnss_loss_end = round((len(route_points) - 1) * 0.88)
    event_positions = sorted({0, gnss_loss_start, gnss_loss_end,
                              *[int(position) for position in entry_positions],
                              *[int(position) for position in exit_positions]})
    state = {"index": 0, "visible": True, "playing": False, "picked": None,
             "timer_started": False, "comparison_visible": True, "zone_visible": True}
    widgets = {}

    def update_status() -> None:
        position = state["index"]
        if inside_zone[position]:
            cellular_status = "2/3 LOST"
        elif np.any(inside_zone[:position]):
            cellular_status = "3/3 RESTORED"
        else:
            cellular_status = "1/3 AVAILABLE"
        if position < gnss_loss_start:
            gnss_status = "AVAILABLE"
        elif position < gnss_loss_end:
            gnss_status = "LOST"
        else:
            gnss_status = "RESTORED"
        route_label = "A: synthetic direct" if trajectory_csv is None else "A: model CSV"
        text = ("REAL DEM - SIGNAL STATES ARE SYNTHETIC\n"
                f"CELLULAR: {cellular_status}  |  GNSS (separate simulated event): {gnss_status}\n"
                f"{'Simulated route' if trajectory_csv is None else 'Model trajectory'}: "
                f"{distance_m[position] / 1000:.1f} / {distance_m[-1] / 1000:.1f} km\n"
                f"Marker: {format_position(route_lat[position], route_lon[position])}\n"
                f"Surface: {route_elevation[position]:.1f} m  |  "
                f"Marker: {marker_altitude[position]:.1f} m  |  "
                f"Above ground: {clearance[position]:.1f} m\n"
                 f"Synthetic cellular zone (R={zone_radius_m / 1000:.1f} km): "
                 f"marker {'INSIDE' if inside_zone[position] else 'outside'}\n"
                 f"{route_label} (orange): {distance_m[-1] / 1000:.1f} km  |  "
                 f"min ground distance ~{np.min(clearance):.0f} m  |  "
                 f"in zone ~{primary_zone_m / 1000:.1f} km")
        if comparison is not None:
            text += (f"\n{comparison['label']} (teal): {comparison['length_m'] / 1000:.1f} km  |  "
                     f"min ground distance ~{comparison['min_clearance_m']:.0f} m  |  "
                     f"in zone ~{comparison['zone_m'] / 1000:.1f} km"
                     f"\nB minus A: {(comparison['length_m'] - distance_m[-1]) / 1000:+.1f} km route, "
                     f"{(comparison['zone_m'] - primary_zone_m) / 1000:+.1f} km in zone")
        text += f"\nVertical display scale: {vertical_exaggeration:g}:1"
        if state["picked"] is not None:
            picked_lat, picked_lon, picked_height = state["picked"]
            text += f"\nSelected: {format_position(picked_lat, picked_lon)}, {picked_height:.1f} m"
        plotter.add_text(text, position="upper_left", font_size=12, color=INK,
                         name="terrain_status", render=False)

    def set_route_visible(visible: bool) -> None:
        state["visible"] = bool(visible)
        if not state["visible"]:
            state["playing"] = False
            if "play" in widgets:
                widgets["play"].GetRepresentation().SetState(0)
        for actor in route_actors:
            actor.SetVisibility(int(state["visible"]))
        plotter.render()

    def toggle_route() -> None:
        set_route_visible(not state["visible"])
        widgets["route"].GetRepresentation().SetState(int(state["visible"]))

    def set_comparison_visible(visible: bool) -> None:
        state["comparison_visible"] = bool(visible)
        if comparison_actor is not None:
            comparison_actor.SetVisibility(int(visible))
        plotter.render()

    def toggle_comparison() -> None:
        set_comparison_visible(not state["comparison_visible"])
        widgets["comparison"].GetRepresentation().SetState(int(state["comparison_visible"]))

    def set_zone_visible(visible: bool) -> None:
        state["zone_visible"] = bool(visible)
        for actor in zone_actors:
            actor.SetVisibility(int(visible))
        plotter.render()

    def toggle_zone() -> None:
        set_zone_visible(not state["zone_visible"])
        widgets["zone"].GetRepresentation().SetState(int(state["zone_visible"]))

    def set_playing(playing: bool) -> None:
        if playing and not state["visible"]:
            set_route_visible(True)
            widgets["route"].GetRepresentation().SetState(1)
        state["playing"] = bool(playing)
        if state["playing"] and not state["timer_started"]:
            # VTK cannot create a timer until the interactive window is initialized.
            plotter.add_timer_event(max_steps=1_000_000, duration=120, callback=animate)
            state["timer_started"] = True

    def toggle_animation() -> None:
        set_playing(not state["playing"])
        widgets["play"].GetRepresentation().SetState(int(state["playing"]))

    def show_position(position: int) -> None:
        state["index"] = position
        marker.position = (route_east[position], route_north[position],
                           marker_altitude[position] * vertical_exaggeration)
        surface_foot.position = (route_east[position], route_north[position],
                                 route_elevation[position] * vertical_exaggeration)
        guide_mesh.points = guide_points(position)
        update_status()
        plotter.render()

    def animate(_step: int) -> None:
        if state["playing"]:
            show_position((state["index"] + 1) % len(route_points))

    def next_event() -> None:
        state["playing"] = False
        widgets["play"].GetRepresentation().SetState(0)
        next_position = next((position for position in event_positions if position > state["index"]),
                             event_positions[0])
        show_position(next_position)

    def pick_surface(point) -> None:
        if point is None or not np.all(np.isfinite(point)):
            return
        picked_lon, picked_lat = local_to_geo.transform(float(point[0]), float(point[1]))
        with rasterio.open(dem_path) as picked_dataset:
            picked_x, picked_y = local_to_source.transform(float(point[0]), float(point[1]))
            sample = next(picked_dataset.sample([(picked_x, picked_y)], masked=True))[0]
        if np.ma.is_masked(sample) or not np.isfinite(float(sample)):
            return
        state["picked"] = (picked_lat, picked_lon, float(sample))
        update_status()
        plotter.render()

    plotter.enable_trackball_style()
    plotter.enable_surface_point_picking(callback=pick_surface, left_clicking=False,
                                         show_point=False, show_message=False)
    plotter.add_text("LMB rotate  |  wheel zoom  |  middle drag pan\n"
                     "R reset  |  T route  |  C compare  |  Z zone  |  A play  |  N next event  |  right click inspect",
                     position="lower_left", font_size=11, color=INK)
    widgets["route"] = plotter.add_checkbox_button_widget(
        set_route_visible, value=True, position=(15, 85), size=28,
        color_on=UI_ACCENT, color_off="#A8B9BE", background_color=BACKGROUND
    )
    widgets["play"] = plotter.add_checkbox_button_widget(
        set_playing, value=False, position=(15, 130), size=28,
        color_on=UI_ACCENT, color_off="#A8B9BE", background_color=BACKGROUND
    )
    plotter.add_text("Show route", position=(54, 91), font_size=11, color=INK)
    plotter.add_text("Animate marker", position=(54, 136), font_size=11, color=INK)
    if comparison_actor is not None:
        widgets["comparison"] = plotter.add_checkbox_button_widget(
            set_comparison_visible, value=True, position=(15, 220), size=28,
            color_on=UI_ACCENT, color_off="#A8B9BE", background_color=BACKGROUND
        )
        plotter.add_text("Compare B", position=(54, 226), font_size=11, color=INK)
    widgets["zone"] = plotter.add_checkbox_button_widget(
        set_zone_visible, value=True, position=(15, 265), size=28,
        color_on=UI_ACCENT, color_off="#A8B9BE", background_color=BACKGROUND
    )
    plotter.add_text("Synthetic zone", position=(54, 271), font_size=11, color=INK)
    next_widget = {}

    def click_next_event(_value: bool) -> None:
        next_event()
        next_widget["button"].GetRepresentation().SetState(0)

    next_widget["button"] = plotter.add_checkbox_button_widget(
        click_next_event, value=False, position=(15, 310), size=28,
        color_on=UI_ACCENT, color_off="#A8B9BE", background_color=BACKGROUND
    )
    plotter.add_text("Next signal event", position=(54, 316), font_size=11, color=INK)
    update_status()
    plotter.view_isometric()
    plotter.reset_camera()
    plotter.camera.zoom(1.15)
    initial_camera = tuple(tuple(float(value) for value in part) for part in plotter.camera_position)

    def reset_camera() -> None:
        plotter.camera_position = initial_camera
        plotter.render()

    reset_widget = {}

    def click_reset(_value: bool) -> None:
        reset_camera()
        reset_widget["button"].GetRepresentation().SetState(0)

    reset_widget["button"] = plotter.add_checkbox_button_widget(
        click_reset, value=False, position=(15, 175), size=28,
        color_on=UI_ACCENT, color_off="#A8B9BE", background_color=BACKGROUND
    )
    plotter.add_text("Reset view", position=(54, 181), font_size=11, color=INK)
    plotter.add_key_event("r", reset_camera)
    plotter.add_key_event("t", toggle_route)
    if comparison_actor is not None:
        plotter.add_key_event("c", toggle_comparison)
    plotter.add_key_event("z", toggle_zone)
    plotter.add_key_event("a", toggle_animation)
    plotter.add_key_event("n", next_event)
    return plotter


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dem", type=Path, default=DEFAULT_DEM, help="Local GeoTIFF (PNG/GIF require EPSG:4326)")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    route = parser.add_mutually_exclusive_group()
    route.add_argument("--waypoint", type=parse_waypoint, action="append", metavar="LAT,LON",
                       help="Repeat at least twice, in travel order")
    route.add_argument("--demo-route", action="store_true", help="Use a clearly labelled example route inside the DEM")
    route.add_argument("--trajectory-csv", type=Path, help="Model XYZ sequence: x_m,y_m,z_m")
    parser.add_argument("--trajectory-crs", help="Projected metre CRS for trajectory CSV X/Y; default: DEM-centred AEQD")
    parser.add_argument("--comparison-csv", type=Path, help="Second scenario XYZ sequence for interactive comparison")
    parser.add_argument("--comparison-crs", help="Projected metre CRS for comparison CSV X/Y")
    parser.add_argument("--vertical-exaggeration", type=float, default=VERTICAL_EXAGGERATION,
                        help="Display-only Z scale in 3D (default: 1.0, true metric proportions)")
    parser.add_argument("--frames", type=int, default=24)
    parser.add_argument("--interactive", action="store_true", help="Open a separate interactive 3D window")
    args = parser.parse_args()
    if not math.isfinite(args.vertical_exaggeration) or args.vertical_exaggeration <= 0:
        parser.error("--vertical-exaggeration must be positive and finite")
    if args.interactive:
        plotter = create_interactive_plotter(args.dem, args.waypoint,
                                             vertical_exaggeration=args.vertical_exaggeration,
                                             trajectory_csv=args.trajectory_csv,
                                              trajectory_crs=args.trajectory_crs,
                                              comparison_csv=args.comparison_csv,
                                              comparison_crs=args.comparison_crs)
        plotter.show(title="Real terrain - interactive 3D", window_size=(1280, 800))
        return
    if (args.trajectory_csv is not None or args.trajectory_crs is not None or
            args.comparison_csv is not None or args.comparison_crs is not None or
            args.vertical_exaggeration != 1.0):
        parser.error("CSV trajectories, their CRS and --vertical-exaggeration require --interactive")
    if not (args.demo_route or args.waypoint):
        parser.error("PNG/GIF modes require --demo-route or at least two --waypoint values")
    waypoints = list(DEMO_WAYPOINTS) if args.demo_route else args.waypoint
    if len(waypoints) < 2:
        parser.error("At least two --waypoint values are required")
    png_path, gif_path = draw(args.dem, args.output_dir, waypoints, args.frames, args.demo_route)
    print(png_path)
    print(gif_path)


if __name__ == "__main__":
    main()
