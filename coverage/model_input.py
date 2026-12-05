"""Read synthetic inputs as a stream, or evaluate an exact point in the same scene."""
from __future__ import annotations
import gzip
import json
from pathlib import Path
from .synthetic import ROOT, RadioScene, load_scene, sha256
from shapely.geometry import Point


class SyntheticCoverage:
    def __init__(self, config='config/connectivity_demo.json', root=ROOT, verify_all=True):
        self.root = Path(root)
        self.cfg, self.boundary, self.district, self.forward, self.inverse = load_scene(config, self.root)
        self.directory = self.root / self.cfg['outputs']['directory']
        self.manifest = json.loads((self.directory / self.cfg['outputs']['manifest']).read_text(encoding='utf-8'))
        if self.manifest.get('schema_version') != 1:
            raise ValueError('Unsupported manifest schema_version')
        if self.manifest.get('data_kind') != 'synthetic':
            raise ValueError('Manifest must identify synthetic data')
        if self.manifest.get('scenario_id') != self.cfg['scenario_id']:
            raise ValueError('Manifest scenario does not match configuration')
        if self.manifest['config_sha256'] != sha256(self.root / config):
            raise ValueError('Configuration changed: regenerate dataset before reading')
        if self.manifest['boundary_sha256'] != sha256(self.root / self.cfg['scope']['boundary_file']):
            raise ValueError('District boundary changed: regenerate dataset')
        keys = self.manifest['files'] if verify_all else ['stations']
        for key in keys:
            entry = self.manifest['files'][key]
            if sha256(self.directory / entry['path']) != entry['sha256']:
                raise ValueError(f'Checksum mismatch: {key}')
        station_doc = json.loads((self.directory / self.cfg['outputs']['stations']).read_text(encoding='utf-8'))
        if (station_doc.get('schema_version') != 1 or station_doc.get('data_kind') != 'synthetic'
                or station_doc.get('scenario_id') != self.cfg['scenario_id']):
            raise ValueError('Station schema/scenario does not match configuration')
        stations = station_doc['features']
        if len(stations) != self.manifest['station_count']:
            raise ValueError('Station count does not match manifest')
        station_ids = [f['properties']['station_id'] for f in stations]
        if len(set(station_ids)) != len(station_ids):
            raise ValueError('Duplicate station IDs')
        self.radio = RadioScene(self.cfg, stations)

    def iter_cells(self):
        """One GeoJSON Feature per line; five height layers inside properties.layers."""
        with gzip.open(self.directory / self.cfg['outputs']['coverage'], 'rt', encoding='utf-8') as stream:
            for line in stream:
                yield json.loads(line)

    def iter_samples(self, height_agl_m):
        """Flat sample records for a selected exported altitude; stream, not load-all."""
        self._check_height(height_agl_m)
        for feature in self.iter_cells():
            p = feature['properties']
            layer = next(layer for layer in p['layers'] if layer['height_agl_m'] == height_agl_m)
            yield {k: p[k] for k in ('cell_id', 'sample_lon', 'sample_lat', 'sample_x_m', 'sample_y_m',
                                    'area_m2', 'ground_elevation_synthetic_m', 'data_kind', 'scenario_id', 'network_id')} | layer

    def _check_height(self, height):
        if height not in self.cfg['grid']['heights_agl_m']:
            raise ValueError('Altitude is not an exported AGL layer; no implicit interpolation')

    def link_at(self, lon, lat, height_agl_m):
        """Re-evaluate terrain-aware link at the actual point, not at a cell centre.

        Can differ near a raster boundary from its cell sample. No live network
        access, future weather or genuine signal measurements are used.
        """
        import math
        if not all(math.isfinite(v) for v in (lon, lat, height_agl_m)):
            raise ValueError('Finite coordinates and altitude required')
        self._check_height(height_agl_m)
        if not self.boundary.covers(Point(lon, lat)):
            raise ValueError('Outside Kobyaysky district; unknown coverage is not no coverage')
        x, y = self.forward.transform(lon, lat)
        result = self.radio.evaluate([[x, y]], [height_agl_m])[0][0]
        return {'data_kind': 'synthetic', 'scenario_id': self.cfg['scenario_id'],
                'lon': lon, 'lat': lat, 'evaluation': 'analytic_terrain_profile_at_query_point', **result}

    def station_footprints(self):
        return json.loads((self.directory / self.cfg['outputs']['station_coverage']).read_text(encoding='utf-8'))
