import copy
import json
from pathlib import Path
import unittest
from unittest.mock import patch
from coverage.synthetic import (ROOT, RadioScene, basic_loss, knife_edge_loss,
                                load_scene, place_stations, terrain_height)
import numpy as np


class SyntheticRadioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg, cls.boundary, cls.district, cls.forward, cls.inverse = load_scene('config/connectivity_demo.json')

    def test_synthetic_terrain_is_nonflat_and_reproducible(self):
        x = np.linspace(-180000, 180000, 100)
        z = terrain_height(x, x / 2, self.cfg['seed'])
        self.assertGreater(float(np.ptp(z)), 500)
        np.testing.assert_array_equal(z, terrain_height(x, x / 2, self.cfg['seed']))

    def test_station_placement_in_scope_and_minimum_spacing(self):
        sites = place_stations(self.cfg, self.district, self.inverse)
        self.assertEqual(sites, place_stations(self.cfg, self.district, self.inverse))
        from shapely.geometry import Point
        for f in sites:
            self.assertTrue(self.boundary.covers(Point(*f['geometry']['coordinates'])))
            self.assertIsNone(f['properties']['coverage_radius_m'])
        xy = np.array([[f['properties']['x_m'], f['properties']['y_m']] for f in sites])
        d = np.linalg.norm(xy[:, None] - xy[None], axis=-1)
        np.fill_diagonal(d, np.inf)
        self.assertGreaterEqual(float(d.min()), self.cfg['stations']['minimum_spacing_m'])

    def test_border_sample_remains_inside_final_geographic_polygon(self):
        from coverage.synthetic import clipped_cell_sample
        from shapely.geometry import box, Point
        # Thin real district-border sliver: a projected representative point
        # can fall outside after inverse projection and geographic clipping.
        geom = self.district.intersection(box(-167000, -79000, -166000, -78000))
        final, xy = clipped_cell_sample(geom, self.boundary, self.forward, self.inverse)
        point = Point(*self.inverse.transform(*xy))
        self.assertTrue(final.covers(point))
        self.assertTrue(self.boundary.covers(point))

    def station(self, station_id='test', x=0, **changes):
        p = {'station_id': station_id, 'x_m': x, 'y_m': 0, 'antenna_elevation_synthetic_m': 40,
             'antenna_gain_dbi': 12, 'feeder_loss_db': 3, 'tx_power_downlink_dbm': 40,
             'rx_sensitivity_uplink_dbm': -102}
        p.update(changes)
        return {'properties': p}

    def test_reference_path_loss_and_knife_edge_formula(self):
        self.assertAlmostEqual(float(basic_loss(1000, 900, 2.7)), 91.5348501888, places=5)
        self.assertAlmostEqual(float(knife_edge_loss(0)), 6.03285, places=4)
        self.assertEqual(float(knife_edge_loss(-1)), 0)
        self.assertGreater(float(basic_loss(10000, 900, 2.7)), float(basic_loss(5000, 900, 2.7)))

    def test_ridge_shadows_link_instead_of_circular_radius(self):
        radio = RadioScene(self.cfg, [self.station()])
        xy = [[3000, 0], [0, 3000]]  # same distance, different terrain in the path
        def ridge(x, y, seed):
            return 500 * np.exp(-((np.asarray(x) - 1500) / 160) ** 2) * np.exp(-(np.asarray(y) / 300) ** 2)
        with patch('coverage.synthetic.terrain_height', ridge):
            east, north = radio.evaluate(xy, [50])
        self.assertEqual(east[0]['link_status'], 'unavailable')
        self.assertNotEqual(north[0]['link_status'], 'unavailable')
        self.assertGreater(east[0]['diffraction_loss_db'], north[0]['diffraction_loss_db'])

    def test_altitude_changes_shadowing(self):
        radio = RadioScene(self.cfg, [self.station()])
        def ridge(x, y, seed):
            return 180 * np.exp(-((np.asarray(x) - 1500) / 160) ** 2)
        with patch('coverage.synthetic.terrain_height', ridge):
            low, high = radio.evaluate([[3000, 0]], [50, 500])[0]
        self.assertGreater(low['diffraction_loss_db'], high['diffraction_loss_db'])

    def test_downlink_alone_is_not_bidirectional_connectivity(self):
        radio = RadioScene(self.cfg, [self.station(rx_sensitivity_uplink_dbm=-60)])
        with patch('coverage.synthetic.terrain_height', lambda x, y, seed: np.zeros_like(x)):
            row = radio.evaluate([[1000, 0]], [50])[0][0]
        self.assertGreater(row['downlink_margin_db'], 0)
        self.assertLess(row['uplink_margin_db'], 0)
        self.assertEqual(row['link_status'], 'unavailable')
        self.assertIsNone(row['serving_station_id'])
        self.assertEqual(row['packet_loss_probability'], 1)

    def test_never_mix_uplink_and_downlink_of_different_stations(self):
        stations = [self.station('strong_dl', rx_sensitivity_uplink_dbm=-60),
                    self.station('strong_ul', tx_power_downlink_dbm=-20)]
        with patch('coverage.synthetic.terrain_height', lambda x, y, seed: np.zeros_like(x)):
            row = RadioScene(self.cfg, stations).evaluate([[1000, 0]], [50])[0][0]
        self.assertEqual(row['link_status'], 'unavailable')

    def test_evaluation_horizon_does_not_hide_viable_uplink(self):
        cfg = copy.deepcopy(self.cfg)
        cfg['propagation']['max_evaluation_distance_m'] = 1000
        with self.assertRaises(ValueError):
            RadioScene(cfg, [self.station()])


if __name__ == '__main__':
    unittest.main()
