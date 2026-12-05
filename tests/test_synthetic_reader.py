"""Consumer/transport tests; fixtures never modify the published payload."""
import copy
import gzip
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from coverage.model_input import SyntheticCoverage
from coverage.synthetic import ROOT, compact, sha256, write_json


class ReaderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.live = SyntheticCoverage()
        cls.first = next(cls.live.iter_cells())

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='firma-reader-', dir=ROOT)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        assert self.root.is_relative_to(ROOT)
        cfg = self.live.cfg
        for name in ['config/connectivity_demo.json', cfg['scope']['boundary_file']]:
            target = self.root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, target)
        self.out = self.root / cfg['outputs']['directory']
        self.out.mkdir(parents=True)
        self.manifest = copy.deepcopy(self.live.manifest)
        for key, entry in self.manifest['files'].items():
            path = self.out / entry['path']
            if key == 'stations':
                shutil.copyfile(self.live.directory / entry['path'], path)
            elif key == 'coverage':
                with gzip.open(path, 'wt', encoding='utf-8') as f:
                    f.write(compact(self.first) + '\n')
            else:
                path.write_text('{"fixture":true}', encoding='utf-8')
            entry.update(bytes=path.stat().st_size, sha256=sha256(path))
        self.manifest['cell_count'] = 1
        self.manifest['layer_record_count'] = 5
        self.save_manifest()

    def save_manifest(self):
        write_json(self.out / 'manifest.json', self.manifest)

    def test_stream_and_flatten_all_altitude_layers(self):
        ds = SyntheticCoverage(root=self.root)
        self.assertEqual(len(list(ds.iter_cells())), 1)
        for height in ds.cfg['grid']['heights_agl_m']:
            row = next(ds.iter_samples(height))
            self.assertEqual(row['height_agl_m'], height)
            self.assertEqual(row['data_kind'], 'synthetic')
            json.dumps(row, allow_nan=False)

    def test_default_rejects_corrupted_coverage_before_first_read(self):
        with (self.out / self.live.cfg['outputs']['coverage']).open('ab') as f:
            f.write(b'corrupted transport')
        with self.assertRaisesRegex(ValueError, 'Checksum mismatch: coverage'):
            SyntheticCoverage(root=self.root)

    def test_default_rejects_corrupted_terrain(self):
        (self.out / self.live.cfg['outputs']['terrain']).write_bytes(b'broken')
        with self.assertRaisesRegex(ValueError, 'Checksum mismatch: terrain'):
            SyntheticCoverage(root=self.root)

    def test_rejects_mixed_scenarios(self):
        self.manifest['scenario_id'] = 'another-run'
        self.save_manifest()
        with self.assertRaisesRegex(ValueError, 'scenario'):
            SyntheticCoverage(root=self.root)

    def test_rejects_future_manifest_schema(self):
        self.manifest['schema_version'] = 999
        self.save_manifest()
        with self.assertRaisesRegex(ValueError, 'schema_version'):
            SyntheticCoverage(root=self.root)

    def test_rejects_changed_config(self):
        with (self.root / 'config/connectivity_demo.json').open('a') as f:
            f.write('\n')
        with self.assertRaisesRegex(ValueError, 'Configuration changed'):
            SyntheticCoverage(root=self.root)

    def test_rejects_changed_boundary(self):
        with (self.root / self.live.cfg['scope']['boundary_file']).open('a') as f:
            f.write('\n')
        with self.assertRaisesRegex(ValueError, 'boundary changed'):
            SyntheticCoverage(root=self.root)

    def test_rejects_duplicate_station_ids_even_with_matching_hash(self):
        path = self.out / self.live.cfg['outputs']['stations']
        doc = json.loads(path.read_text(encoding='utf-8'))
        doc['features'][1]['properties']['station_id'] = doc['features'][0]['properties']['station_id']
        write_json(path, doc)
        self.manifest['files']['stations']['sha256'] = sha256(path)
        self.save_manifest()
        with self.assertRaisesRegex(ValueError, 'Duplicate station IDs'):
            SyntheticCoverage(root=self.root)

    def test_rejects_unsupported_height_outside_and_nonfinite_coordinates(self):
        ds = SyntheticCoverage(root=self.root)
        for point in [(129.7,62,100), (130,65.5,123), (float('nan'),65.5,100),
                      (130,float('inf'),100), (130,65.5,float('nan'))]:
            with self.subTest(point=point), self.assertRaises(ValueError):
                ds.link_at(*point)
        with self.assertRaises(ValueError):
            next(ds.iter_samples(123))

    def test_paths_work_from_an_unrelated_current_directory(self):
        cwd = Path.cwd()
        try:
            os.chdir(self.root)
            ds = SyntheticCoverage(root=ROOT)
            self.assertEqual(next(ds.iter_cells())['id'], self.first['id'])
        finally:
            os.chdir(cwd)

    def test_real_payload_recalculation_across_region_and_all_states_heights(self):
        cases = {}
        spatial = []
        expected = {(h, status) for h in self.live.cfg['grid']['heights_agl_m']
                    for status in ('available', 'degraded', 'unavailable')}
        count = 0
        for index, feature in enumerate(self.live.iter_cells()):
            count += 1
            p = feature['properties']
            for layer in p['layers']:
                cases.setdefault((layer['height_agl_m'], layer['link_status']), (p, layer))
                if index % 7000 == 0:
                    spatial.append((p, layer))
        self.assertEqual(count, self.live.manifest['cell_count'])
        self.assertEqual(set(cases), expected)
        for p, expected_row in list(cases.values()) + spatial:
            actual = self.live.link_at(p['sample_lon'], p['sample_lat'], expected_row['height_agl_m'])
            self.assertEqual(actual['link_status'], expected_row['link_status'])
            self.assertEqual(actual['serving_station_id'], expected_row['serving_station_id'])
            self.assertEqual(actual['reachable_station_ids'], expected_row['reachable_station_ids'])
            if expected_row['link_margin_db'] is not None:
                self.assertAlmostEqual(actual['link_margin_db'], expected_row['link_margin_db'], delta=.001)
            json.dumps(actual, allow_nan=False)


if __name__ == '__main__':
    unittest.main()
