import unittest
from unittest.mock import patch
import numpy as np
from app import DEM, calculate
from route_cli import load_dem
from routing import Limits
from scripts.visualize_terrain import resample_local_path


class IntegrationTests(unittest.TestCase):
    def test_coverage_fog_is_white_signal_weighted_and_transparent_without_signal(self):
        from cellular_view import coverage_rgba
        rgba = coverage_rgba(np.array([0., .5, 1., np.nan]), np.ones(4))
        np.testing.assert_array_equal(rgba[0, :3], [255, 255, 255])
        np.testing.assert_array_equal(rgba[1, :3], [255, 255, 255])
        np.testing.assert_array_equal(rgba[2, :3], [255, 255, 255])
        self.assertEqual(rgba[0, 3], 0)
        self.assertGreater(rgba[1, 3], 0)
        self.assertLess(rgba[1, 3], rgba[2, 3])
        self.assertEqual(rgba[3, 3], 0)

    def test_frame_clock_does_not_drive_telemetry_at_frame_rate(self):
        from scripts.visualize_terrain import create_interactive_plotter
        from app import OUTPUT
        scene = create_interactive_plotter(DEM, trajectory_csv=OUTPUT/'route.csv',
                                           off_screen=True, cellular_sim=True)
        try:
            self.assertFalse(any('synthetic' in name for name in scene.renderer.actors))
            self.assertIn('coverage_area', scene.renderer.actors)
            self.assertEqual(len(scene._coverage_field.samples), 5140)
            self.assertNotIn('simulated_signal_gap', scene.renderer.actors)
            self.assertNotIn('simulated_gnss_gap_boundary', scene.renderer.actors)
            self.assertNotIn('no_signal_boundary', scene.renderer.actors)
            self.assertGreaterEqual(scene.renderer.actors['coverage_area'].prop.opacity, .85)
            self.assertIn('Coverage RGBA',scene._coverage_overlay.array_names)
            center = scene._zone_center
            outer = scene._zone_wind(center[0]+15000, center[1], center[2], 60)
            inner = scene._zone_wind(*center, 60)
            self.assertGreater(np.linalg.norm(inner), np.linalg.norm(outer)+5)
            self.assertFalse(scene._cellular_clock['follow'])
            self.assertGreater(scene.renderer.actors['actual_drone'].scale[0], 1)
            camera_before = np.asarray(scene.camera.position).copy()
            with patch.object(scene, 'render'):
                scene._camera_move('forward')
            self.assertGreater(np.linalg.norm(np.asarray(scene.camera.position)-camera_before), 1000)
            self.assertGreater(scene.renderer.actors['actual_drone'].scale[0], 1)
            sim = scene._cellular_simulation
            self.assertEqual(sim.forecast_profile,'ridge')
            self.assertEqual(sim.wind_predictor.forecaster.method,'ridge')
            with patch.object(scene, 'render'), patch('cellular_view.perf_counter', return_value=100.):
                scene._cellular_play(True)
                for i in range(1, 16):
                    with patch('cellular_view.perf_counter', return_value=100+i/30):
                        scene._cellular_tick()
                self.assertAlmostEqual(sim.time, .5, delta=.021)
                self.assertEqual(sim.sent, 1)
                scene._cellular_play(False)
                before = sim.time
                with patch('cellular_view.perf_counter', return_value=110.):
                    scene._cellular_tick()
                self.assertEqual(sim.time, before)
                with patch('cellular_view.perf_counter', return_value=200.):
                    scene._set_time_scale(10)
                    scene._cellular_play(True)
                for i in range(1, 16):
                    with patch('cellular_view.perf_counter', return_value=200+i/30):
                        scene._cellular_tick()
                self.assertAlmostEqual(sim.time, before+5, delta=.021)
                self.assertGreater(sim.sent, 1)
        finally:
            scene.close()

    def test_projection_matches_map(self):
        source, grid, transform, sample, crs = load_dem(DEM, 20)
        try:
            x, y = transform.transform(130.49972222222223, 65.50013888888888)
            self.assertAlmostEqual(x, 0, places=5)
            self.assertAlmostEqual(y, 0, places=5)
            self.assertIsNone(sample(1e9, 1e9))
        finally:
            source.close()

    def test_animation_preserves_corners(self):
        points = np.array([[0, 0, 100], [123, 80, 110], [555, 0, 100]], dtype=float)
        _, resampled = resample_local_path(points, 3)
        for point in points:
            self.assertTrue(np.any(np.all(np.isclose(resampled, point), axis=1)))

    def test_stress_wind_rises_smoothly_into_zone(self):
        from scripts.stress_wind import stress_field
        field = stress_field(lambda *args: np.array([0., 10., 0.]), np.array([0., 0., 500.]), 25.)
        self.assertAlmostEqual(np.linalg.norm(field(20000, 0, 500, 0)), 10.)
        self.assertAlmostEqual(np.linalg.norm(field(0, 0, 500, 0)), 25.)
        self.assertLess(np.linalg.norm(field(13999, 0, 500, 0)-field(14001, 0, 500, 0)), .001)

    def test_outside_endpoint_rejected(self):
        with self.assertRaisesRegex(ValueError, 'outside'):
            calculate((60, 130), (65.8, 130.8), Limits(100, 500, 2000))

    def test_nonfinite_limits_rejected(self):
        with self.assertRaises(ValueError):
            Limits(100, float('inf'), 2000)


if __name__ == '__main__':
    unittest.main()
