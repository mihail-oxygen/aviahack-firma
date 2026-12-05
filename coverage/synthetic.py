"""Reproducible, entirely synthetic radio scene over the real district boundary.

Run: python -m coverage.synthetic --config config/connectivity_demo.json
No circular coverage buffers: cell classification follows sampled terrain profiles.
"""
from __future__ import annotations
import argparse
import collections
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / '.vendor'))
import numpy as np
import shapely
from shapely.geometry import Point, box, shape, mapping
from shapely.ops import transform, unary_union
from pyproj import Transformer


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def terrain_height(x, y, seed):
    """Analytic non-flat surface, metres in a synthetic vertical datum."""
    x, y = np.asarray(x), np.asarray(y)
    phase = (seed % 997) / 997 * 2 * math.pi
    broad = 240 * np.sin(x / 19000 + phase) + 180 * np.cos(y / 24000 - phase)
    ridge1 = 800 * np.exp(-((y - .38 * x + 18000) / 8500) ** 2)
    ridge2 = 650 * np.exp(-((x + .55 * y - 35000) / 11000) ** 2)
    hills = 200 * np.sin((x + y) / 6500 + phase) ** 2
    detail = 70 * np.sin(x / 1600 + phase) * np.cos(y / 2200)
    valley = 180 * np.exp(-((y + .7 * x - 10000) / 6000) ** 2)
    return 800 + broad + ridge1 + ridge2 + hills + detail - valley


def knife_edge_loss(v):
    v = np.asarray(v)
    return np.where(v <= -.78, 0., 6.9 + 20 * np.log10(np.sqrt((v - .1) ** 2 + 1) + v - .1))


def basic_loss(distance_m, frequency_mhz, exponent):
    d = np.maximum(np.asarray(distance_m), 1.)
    return (32.45 + 20 * np.log10(frequency_mhz) + 20 * np.log10(d / 1000)
            + 10 * (exponent - 2) * np.log10(np.maximum(d / 1000, 1)))


def load_scene(config_path, root=ROOT):
    config_path = Path(config_path)
    if not config_path.is_absolute():
        config_path = root / config_path
    cfg = json.loads(config_path.read_text(encoding='utf-8'))
    if cfg['schema_version'] != 1 or cfg['data_kind'] != 'synthetic':
        raise ValueError('Unsupported or non-synthetic configuration')
    if cfg['scope']['osm_relation_id'] != 1399832:
        raise ValueError('Only Kobyaysky district is authorized')
    for value in (cfg['grid']['step_m'], cfg['stations']['spacing_m'],
                  cfg['propagation']['profile_step_m'], cfg['propagation']['max_evaluation_distance_m']):
        if not math.isfinite(value) or value <= 0:
            raise ValueError('Invalid spatial step/distance')
    if not cfg['grid']['heights_agl_m'] or any(h <= 0 for h in cfg['grid']['heights_agl_m']):
        raise ValueError('Positive altitude layers required')
    if cfg['propagation']['path_loss_exponent'] < 2:
        raise ValueError('This synthetic model requires exponent >= 2')
    boundary_path = root / cfg['scope']['boundary_file']
    doc = json.loads(boundary_path.read_text(encoding='utf-8'))
    boundary = shape(doc['geometry'])
    if not boundary.is_valid or boundary.is_empty:
        raise ValueError('Invalid district boundary')
    forward = Transformer.from_crs(4326, cfg['coordinates']['metric_crs'], always_xy=True)
    inverse = Transformer.from_crs(cfg['coordinates']['metric_crs'], 4326, always_xy=True)
    projected = transform(forward.transform, boundary)
    return cfg, boundary, projected, forward, inverse


def place_stations(cfg, district, inverse):
    rng = np.random.default_rng(cfg['seed'])
    spacing = cfg['stations']['spacing_m']
    jitter = cfg['stations']['jitter_fraction'] * spacing
    xmin, ymin, xmax, ymax = district.bounds
    points = []
    row = 0
    for y in np.arange(math.floor(ymin / spacing) * spacing, ymax + spacing, spacing * math.sqrt(3) / 2):
        for x in np.arange(math.floor(xmin / spacing) * spacing, xmax + spacing, spacing):
            sx = x + (spacing / 2 if row % 2 else 0) + rng.uniform(-jitter, jitter)
            sy = y + rng.uniform(-jitter, jitter)
            if not district.covers(Point(sx, sy)):
                continue
            if any(math.hypot(sx - px, sy - py) < cfg['stations']['minimum_spacing_m'] for px, py in points):
                continue
            points.append((sx, sy))
        row += 1
    if not points:
        p = district.representative_point()
        points.append((p.x, p.y))
    features = []
    for i, (x, y) in enumerate(points):
        lon, lat = inverse.transform(x, y)
        z = float(terrain_height(x, y, cfg['propagation']['terrain_seed_phase']))
        radio = cfg['stations']
        h = float(rng.choice(radio['antenna_heights_agl_m']))
        features.append({'type': 'Feature', 'id': f'syn-bs-{i:04d}',
            'geometry': {'type': 'Point', 'coordinates': [lon, lat]},
            'properties': {'station_id': f'syn-bs-{i:04d}', 'data_kind': 'synthetic',
                'scenario_id': cfg['scenario_id'], 'record_kind': 'synthetic_base_station',
                'network_id': cfg['channel']['network_id'], 'x_m': x, 'y_m': y,
                'ground_elevation_synthetic_m': z, 'antenna_height_agl_m': h,
                'antenna_elevation_synthetic_m': z + h, 'real_elevation_amsl_m': None,
                'antenna_pattern': radio['antenna_pattern'], 'azimuth_deg': None, 'downtilt_deg': 0,
                'antenna_gain_dbi': radio['antenna_gain_dbi'], 'feeder_loss_db': radio['feeder_loss_db'],
                'tx_power_downlink_dbm': radio['tx_power_downlink_dbm'],
                'rx_sensitivity_uplink_dbm': radio['rx_sensitivity_uplink_dbm'],
                'frequency_downlink_mhz': cfg['propagation']['frequency_downlink_mhz'],
                'frequency_uplink_mhz': cfg['propagation']['frequency_uplink_mhz'],
                'coverage_radius_m': None, 'range_kind': 'terrain_dependent_no_single_radius',
                'provenance': 'generated_triangular_lattice_with_jitter_not_real_operator_data'}})
    return features


class RadioScene:
    def __init__(self, cfg, stations):
        self.cfg = cfg
        self.stations = [f['properties'] for f in stations]
        if not self.stations:
            raise ValueError('Stations required')
        self.xy = np.array([[s['x_m'], s['y_m']] for s in self.stations])
        self.z = np.array([s['antenna_elevation_synthetic_m'] for s in self.stations])
        p, r = cfg['propagation'], cfg['receiver']
        # Reject an evaluation horizon that would discard a potentially usable link.
        for s in self.stations:
            loss_at_limit = float(basic_loss(p['max_evaluation_distance_m'], p['frequency_uplink_mhz'], p['path_loss_exponent'])) + p['excess_loss_db']
            margin = (r['tx_power_uplink_dbm'] + r['antenna_gain_dbi'] - r['feeder_loss_db']
                      + s['antenna_gain_dbi'] - s['feeder_loss_db'] - loss_at_limit
                      - s['rx_sensitivity_uplink_dbm'] - p['fade_margin_db'])
            if margin >= 0:
                raise ValueError('Evaluation distance too small: uplink could work beyond it')

    def evaluate(self, xy, heights, include_masks=False):
        """Return best bidirectional link per point and height, never merge UL/DL sites."""
        xy = np.asarray(xy, dtype=float)
        heights = np.asarray(heights, dtype=float)
        p, r, channel = self.cfg['propagation'], self.cfg['receiver'], self.cfg['channel']
        n, nh = len(xy), len(heights)
        ground = terrain_height(xy[:, 0], xy[:, 1], p['terrain_seed_phase'])
        distance = np.linalg.norm(xy[:, None, :] - self.xy[None, :, :], axis=2)
        pi, si = np.where(distance <= p['max_evaluation_distance_m'])
        best = np.full((n, nh), -np.inf)
        selected = np.full((n, nh), -1, dtype=int)
        reachable = np.zeros((n, nh, len(self.stations)), dtype=bool)
        aux = {k: np.full((n, nh), np.nan) for k in ['uplink_rx_dbm', 'downlink_rx_dbm',
                 'uplink_margin_db', 'downlink_margin_db', 'diffraction_loss_db', 'distance_m', 'max_obstacle_above_los_m']}
        if len(pi):
            d = np.maximum(distance[pi, si], 1.)
            steps = max(2, math.ceil(p['max_evaluation_distance_m'] / p['profile_step_m']))
            t = np.arange(1, steps, dtype=float) / steps
            sx, sy = self.xy[si, 0], self.xy[si, 1]
            px = sx[:, None] + (xy[pi, 0] - sx)[:, None] * t
            py = sy[:, None] + (xy[pi, 1] - sy)[:, None] * t
            surface = terrain_height(px, py, p['terrain_seed_phase'])
            surface += d[:, None] ** 2 * t * (1 - t) / (2 * p['effective_earth_radius_m'])
            wavelength = 299792458 / (max(p['frequency_uplink_mhz'], p['frequency_downlink_mhz']) * 1e6)
            scale = np.sqrt(2 / (wavelength * d[:, None] * t * (1 - t)))
            for hi, height in enumerate(heights):
                receiver_z = ground[pi] + height
                dz = receiver_z - self.z[si]
                los = self.z[si, None] + dz[:, None] * t
                obstruction = surface - los
                v = np.max(obstruction * scale, axis=1)
                diffraction = knife_edge_loss(v)
                slant = np.hypot(d, dz)
                ul_loss = basic_loss(slant, p['frequency_uplink_mhz'], p['path_loss_exponent']) + p['excess_loss_db'] + diffraction
                dl_loss = basic_loss(slant, p['frequency_downlink_mhz'], p['path_loss_exponent']) + p['excess_loss_db'] + diffraction
                gain = np.array([self.stations[i]['antenna_gain_dbi'] - self.stations[i]['feeder_loss_db'] for i in si])
                ul = r['tx_power_uplink_dbm'] + r['antenna_gain_dbi'] - r['feeder_loss_db'] + gain - ul_loss
                dl = np.array([self.stations[i]['tx_power_downlink_dbm'] for i in si]) + gain + r['antenna_gain_dbi'] - r['feeder_loss_db'] - dl_loss
                um = ul - np.array([self.stations[i]['rx_sensitivity_uplink_dbm'] for i in si]) - p['fade_margin_db']
                dm = dl - r['rx_sensitivity_downlink_dbm'] - p['fade_margin_db']
                margins = np.minimum(um, dm)
                reachable[pi, hi, si] = margins >= 0
                values = [ul, dl, um, dm, diffraction, d, np.max(obstruction, axis=1)]
                # pi/si are ordered by point then station; first ID wins a tie.
                for j in range(len(pi)):
                    idx = pi[j]
                    if margins[j] > best[idx, hi]:
                        best[idx, hi] = margins[j]
                        selected[idx, hi] = si[j]
                        for key, value in zip(aux, values):
                            aux[key][idx, hi] = value[j]
        result = []
        for i in range(n):
            layers = []
            for hidx, height in enumerate(heights):
                margin = best[i, hidx]
                available = bool(margin >= 0)
                status = 'available' if margin >= p['degraded_margin_db'] else ('degraded' if available else 'unavailable')
                q = float(np.clip(margin / (2 * p['degraded_margin_db']), 0, 1)) if available else 0.
                # q>0 for an eligible link, including the zero-margin boundary.
                q = max(.01, q) if available else 0.
                chosen = selected[i, hidx]
                row = {'height_agl_m': float(height), 'link_status': status,
                    'signal_quality': round(q, 4), 'serving_station_id': self.stations[chosen]['station_id'] if available else None,
                    'best_candidate_station_id': self.stations[chosen]['station_id'] if chosen >= 0 else None,
                    'reachable_station_ids': [self.stations[k]['station_id'] for k in np.flatnonzero(reachable[i, hidx])],
                    'link_margin_db': round(float(margin), 4) if math.isfinite(margin) else None,
                    'uplink_delay_s': round(channel['uplink_delay_at_good_quality_s'] / max(q, channel['minimum_quality_for_delay']), 4) if available else None,
                    'downlink_delay_s': round(channel['downlink_delay_at_good_quality_s'] / max(q, channel['minimum_quality_for_delay']), 4) if available else None,
                    'packet_loss_probability': round(channel['packet_loss_good'] + (channel['packet_loss_degraded_max'] - channel['packet_loss_good']) * (1 - q), 4) if available else 1.,
                    'reason': 'bidirectional_link_budget' if available else ('insufficient_link_margin' if chosen >= 0 else 'no_viable_station_within_evaluation_distance')}
                for key in aux:
                    value = aux[key][i, hidx]
                    row[key] = round(float(value), 4) if math.isfinite(value) else None
                layers.append(row)
            result.append(layers)
        return (result, reachable) if include_masks else result


def iter_grid(district, step):
    xmin, ymin, xmax, ymax = district.bounds
    i0, i1 = math.floor(xmin / step), math.ceil(xmax / step)
    j0, j1 = math.floor(ymin / step), math.ceil(ymax / step)
    shapely.prepare(district)
    for j in range(j0, j1):
        indices = np.arange(i0, i1)
        squares = shapely.box(indices * step, j * step, (indices + 1) * step, (j + 1) * step)
        valid = np.where(shapely.intersects(district, squares))[0]
        for k in valid:
            geom = squares[k] if district.covers(squares[k]) else district.intersection(squares[k])
            if geom.area <= 1e-5:
                continue
            if geom.geom_type == 'GeometryCollection':
                geom = unary_union([g for g in geom.geoms if g.geom_type in ('Polygon', 'MultiPolygon')])
            yield int(indices[k]), j, geom


def clipped_cell_sample(geom, boundary, forward, inverse):
    """Return final geographic polygon and a sample actually inside it."""
    geographic = transform(inverse.transform, geom).intersection(boundary)
    point = geom.representative_point()
    lon, lat = inverse.transform(point.x, point.y)
    if not geographic.covers(Point(lon, lat)):
        sample = geographic.representative_point()
        point = Point(*forward.transform(sample.x, sample.y))
    return geographic, (point.x, point.y)


def generate(config_path='config/connectivity_demo.json', root=ROOT, progress=True):
    root = Path(root)
    cfg, boundary, district, forward, inverse = load_scene(config_path, root)
    out = root / cfg['outputs']['directory']
    out.mkdir(parents=True, exist_ok=True)
    # Readers must not accept a stale manifest while files are regenerated.
    (out / cfg['outputs']['manifest']).unlink(missing_ok=True)
    stations = place_stations(cfg, district, inverse)
    radio = RadioScene(cfg, stations)
    station_doc = {'type': 'FeatureCollection', 'schema_version': 1, 'data_kind': 'synthetic',
                   'scenario_id': cfg['scenario_id'], 'features': stations,
                   'height_datum': cfg['coordinates']['height_datum']}
    write_json(out / cfg['outputs']['stations'], station_doc)
    # Synthetic terrain is exported separately; real project DEM is never read.
    step = cfg['propagation']['terrain_export_step_m']
    xmin, ymin, xmax, ymax = district.bounds
    tx = np.arange(math.floor(xmin / step) * step, math.ceil(xmax / step) * step + step, step)
    ty = np.arange(math.floor(ymin / step) * step, math.ceil(ymax / step) * step + step, step)
    xx, yy = np.meshgrid(tx, ty)
    zz = terrain_height(xx, yy, cfg['propagation']['terrain_seed_phase'])
    terrain = {'schema_version': 1, 'data_kind': 'synthetic', 'scenario_id': cfg['scenario_id'],
               'metric_crs': cfg['coordinates']['metric_crs'], 'height_datum': cfg['coordinates']['height_datum'],
               'x_m': tx.tolist(), 'y_m': ty.tolist(), 'z_m_rows_y_columns_x': np.round(zz, 3).tolist(),
               'role': 'visualization_grid_only; radio profiles use analytic terrain at <=profile_step_m',
               'terrain_model': cfg['propagation']['terrain_model'], 'seed': cfg['propagation']['terrain_seed_phase']}
    with (out / cfg['outputs']['terrain']).open('wb') as raw:
        with gzip.GzipFile(fileobj=raw, mode='wb', filename='', mtime=0) as zipped:
            zipped.write(compact(terrain).encode('utf-8'))
    counts = [collections.Counter() for _ in cfg['grid']['heights_agl_m']]
    areas = [collections.Counter() for _ in counts]
    zone_geometries = {(h, status): [] for h in range(len(counts)) for status in ('available', 'degraded', 'unavailable')}
    site_geometries = collections.defaultdict(list)
    site_points = collections.defaultdict(list)
    total_area = 0.
    total = 0
    batch = []
    def emit(records, stream):
        nonlocal total, total_area
        sample_xy = []
        geographic_cells = []
        for _, _, geom in records:
            geographic, point_xy = clipped_cell_sample(geom, boundary, forward, inverse)
            sample_xy.append(point_xy)
            geographic_cells.append(geographic)
        xy = np.array(sample_xy)
        layers, reachable = radio.evaluate(xy, cfg['grid']['heights_agl_m'], include_masks=True)
        ground = terrain_height(xy[:, 0], xy[:, 1], cfg['propagation']['terrain_seed_phase'])
        for pos, ((i, j, geom), profile) in enumerate(zip(records, layers)):
            lon, lat = inverse.transform(*xy[pos])
            geographic = geographic_cells[pos]
            feature = {'type': 'Feature', 'id': f'cell:{i}:{j}', 'geometry': mapping(geographic),
                'properties': {'cell_id': f'cell:{i}:{j}', 'data_kind': 'synthetic', 'scenario_id': cfg['scenario_id'],
                    'grid_i': i, 'grid_j': j, 'sample_lon': lon, 'sample_lat': lat,
                    'sample_x_m': float(xy[pos, 0]), 'sample_y_m': float(xy[pos, 1]),
                    'area_m2': geom.area, 'ground_elevation_synthetic_m': round(float(ground[pos]), 3),
                    'network_id': cfg['channel']['network_id'], 'height_model': 'synthetic_terrain_profiles', 'layers': profile}}
            stream.write((compact(feature) + '\n').encode('utf-8'))
            for h, layer in enumerate(profile):
                status = layer['link_status']
                counts[h][status] += 1
                areas[h][status] += geom.area
                zone_geometries[h, status].append(geom)
                for site in np.flatnonzero(reachable[pos, h]):
                    site_geometries[int(site), h].append(geom)
                    site_points[int(site), h].append(xy[pos].tolist())
            total += 1
            total_area += geom.area
        if progress and total % 4096 == 0:
            print(f'Generated {total} cells', flush=True)
    path = out / cfg['outputs']['coverage']
    with path.open('wb') as raw:
        with gzip.GzipFile(fileobj=raw, mode='wb', filename='', mtime=0, compresslevel=6) as stream:
            for item in iter_grid(district, cfg['grid']['step_m']):
                batch.append(item)
                if len(batch) == 512:
                    emit(batch, stream)
                    batch = []
            if batch:
                emit(batch, stream)
    zone_features = []
    for (h, status), geometries in zone_geometries.items():
        if not geometries:
            continue
        merged = unary_union(geometries)
        geo = transform(inverse.transform, merged).intersection(boundary)
        zone_features.append({'type': 'Feature', 'geometry': mapping(geo),
            'properties': {'data_kind': 'synthetic', 'scenario_id': cfg['scenario_id'],
                           'height_agl_m': cfg['grid']['heights_agl_m'][h], 'link_status': status,
                           'zone_kind': 'union_of_classified_grid_cells_not_circular_buffers',
                           'classification': 'sample_based_1km_grid', 'area_m2': merged.area}})
    write_json(out / cfg['outputs']['zones'], {'type': 'FeatureCollection', 'data_kind': 'synthetic', 'features': zone_features})
    station_coverage = []
    for (site, h), geometries in sorted(site_geometries.items()):
        merged = unary_union(geometries)
        delta = np.asarray(site_points[site, h]) - radio.xy[site]
        distances = np.linalg.norm(delta, axis=1)
        bearings = (np.degrees(np.arctan2(delta[:, 0], delta[:, 1])) + 360) % 360
        bins = [None] * 36
        for bearing, dist in zip(bearings, distances):
            k = min(35, int(bearing // 10))
            bins[k] = max(bins[k] or 0, round(float(dist), 3))
        station_coverage.append({'type': 'Feature',
            'geometry': mapping(transform(inverse.transform, merged).intersection(boundary)),
            'properties': {'station_id': stations[site]['id'], 'height_agl_m': cfg['grid']['heights_agl_m'][h],
                'data_kind': 'synthetic', 'scenario_id': cfg['scenario_id'], 'area_m2': merged.area,
                'coverage_kind': 'bidirectional_terrain_aware_grid_samples_overlaps_retained',
                'max_usable_sample_distance_m': round(float(distances.max()), 3),
                'bearing_bin_width_deg': 10, 'bearing_reference': 'clockwise_from_projected_grid_north',
                'max_usable_sample_distance_by_bearing_bin_m': bins,
                'range_warning': 'max sample reach only; gaps may exist before it; not a circular guaranteed radius'}})
    write_json(out / cfg['outputs']['station_coverage'], {'type': 'FeatureCollection',
        'data_kind': 'synthetic', 'features': station_coverage})
    reference_path = root / cfg['scope']['reference_file']
    reference = json.loads(reference_path.read_text(encoding='utf-8'))
    refs = [f for f in reference['features'] if f['properties'].get('within_project_district') is True]
    write_json(out / cfg['outputs']['reference'], {'type': 'FeatureCollection', 'role': 'reference_only_not_used_by_synthetic_radio', 'features': refs})
    if not math.isclose(total_area, district.area, rel_tol=1e-9, abs_tol=.1):
        raise ValueError('Grid does not cover the whole district')
    fractions = [{s: a / district.area for s, a in layer.items()} for layer in areas]
    no_link = sum(layer.get('unavailable', 0) for layer in areas) / (len(areas) * district.area)
    target = cfg['quality_targets']
    if not target['unavailable_area_fraction_all_layers_min'] <= no_link <= target['unavailable_area_fraction_all_layers_max']:
        raise ValueError(f'No-link area target not met: {no_link:.3%}; revise explicit synthetic scenario')
    manifest = {'schema_version': 1, 'data_kind': 'synthetic', 'scenario_id': cfg['scenario_id'],
        'config': str(Path(config_path).as_posix()), 'config_sha256': sha256(root / config_path),
        'boundary_sha256': sha256(root / cfg['scope']['boundary_file']),
        'boundary_attribution': json.loads((root / cfg['scope']['boundary_file']).read_text())['properties'].get('attribution'),
        'station_count': len(stations), 'cell_count': total, 'layer_record_count': total * len(counts),
        'district_area_km2': district.area / 1e6, 'grid_area_km2': total_area / 1e6,
        'reference_count': len(refs), 'heights_agl_m': cfg['grid']['heights_agl_m'],
        'counts_by_height': [dict(c) for c in counts], 'area_fractions_by_height': fractions,
        'mean_unavailable_area_fraction': no_link, 'synthetic_terrain_min_max_m': [float(zz.min()), float(zz.max())],
        'libraries': {'numpy': np.__version__, 'shapely': shapely.__version__},
        'limitations': cfg['limitations'], 'files': {}}
    for key in ('stations', 'coverage', 'terrain', 'zones', 'station_coverage', 'reference'):
        path = out / cfg['outputs'][key]
        manifest['files'][key] = {'path': cfg['outputs'][key], 'bytes': path.stat().st_size, 'sha256': sha256(path)}
    write_json(out / cfg['outputs']['manifest'], manifest)
    if progress:
        print(json.dumps({k: manifest[k] for k in ['station_count', 'cell_count', 'layer_record_count', 'mean_unavailable_area_fraction', 'area_fractions_by_height']}, indent=2), flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='config/connectivity_demo.json')
    args = parser.parse_args()
    generate(args.config)


if __name__ == '__main__':
    main()
