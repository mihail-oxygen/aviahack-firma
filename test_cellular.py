import unittest
import numpy as np
from cellular_sim import CellularSimulation
from simulation_wind import SimulationWind


ROUTE = [[0, 0, 500], [100000, 0, 500]]


class CellularTests(unittest.TestCase):
    def test_calm_stays_on_route_and_sensor_noise_does_not_trigger_return(self):
        sim = CellularSimulation(ROUTE, measurement_noise_m=.8)
        sim.step(30)
        self.assertAlmostEqual(sim.error, 0)
        self.assertFalse(any(e['correction_active'] for e in sim.events))
        self.assertGreater(sim.received, 25)

    def test_wind_accumulates_drift_without_position_jumps(self):
        sim = CellularSimulation(ROUTE, wind=lambda *args: (0, 3, 0))
        previous = sim.position.copy()
        for _ in range(100):
            sim.step(.02)
            self.assertLess(np.linalg.norm(sim.position-previous), 1.)
            previous = sim.position.copy()
        self.assertAlmostEqual(sim.error, 6.)
        self.assertEqual(sim.command, 0)
        self.assertFalse(sim.active)

    def test_constant_wind_returns_inside_inner_threshold_and_holds_trim(self):
        for direction in (-3., 3.):
            sim = CellularSimulation(ROUTE, wind=lambda *args: (0, direction, 0))
            sim.step(60)
            self.assertLess(abs(sim.error), sim.exit_threshold)
            self.assertAlmostEqual(sim.applied_correction, -direction, places=3)
            self.assertTrue(any(e['correction_active'] for e in sim.events))
            self.assertFalse(sim.active)

    def test_delayed_packets_cannot_correct_instantly(self):
        sim = CellularSimulation(ROUTE, wind=lambda *args: (0, 3, 0), uplink_s=2, downlink_s=2)
        sim.step(7.5)
        self.assertEqual(sim.command, 0)
        self.assertAlmostEqual(sim.error, 22.5)
        sim.step(2)
        self.assertLess(sim.applied_correction, 0)

    def test_acceleration_is_bounded(self):
        sim = CellularSimulation(ROUTE, wind=lambda *args: (0, 3, 0))
        previous = 0.
        for _ in range(1500):
            sim.step(.02)
            self.assertLessEqual(abs(sim.applied_correction-previous), sim.acceleration*.02+1e-9)
            previous = sim.applied_correction

    def test_position_and_heading_stay_continuous_at_route_corner(self):
        sim = CellularSimulation([[0,0,500],[100,0,500],[100,100,500]], speed_mps=20)
        sim.actual_xy[1] = 50.
        previous_position = sim.position.copy()
        previous_heading = np.arctan2(sim.air_velocity[1], sim.air_velocity[0])
        for _ in range(600):
            sim.step(.02)
            self.assertLess(np.linalg.norm(sim.position-previous_position), .41)
            heading = np.arctan2(sim.air_velocity[1], sim.air_velocity[0])
            delta = np.arctan2(np.sin(heading-previous_heading), np.cos(heading-previous_heading))
            self.assertLessEqual(abs(delta), np.radians(6)*.02+1e-8)
            previous_position, previous_heading = sim.position.copy(), heading

    def test_wind_changes_along_route_progress(self):
        calm = CellularSimulation(ROUTE)
        tailwind = CellularSimulation(ROUTE, wind=lambda *args: (3, 0, 0))
        calm.step(10)
        tailwind.step(10)
        self.assertAlmostEqual(tailwind.distance-calm.distance, 30, places=5)

    def test_time_partition_does_not_change_physics(self):
        a = CellularSimulation(ROUTE, wind=SimulationWind())
        b = CellularSimulation(ROUTE, wind=SimulationWind())
        for _ in range(600):
            a.step(.1)
        for _ in range(3000):
            b.step(.02)
        np.testing.assert_allclose(a.position, b.position, atol=.01)

    def test_wind_is_reproducible_and_gust_is_smooth(self):
        a, b = SimulationWind(), SimulationWind()
        for t in (0, 20, 28, 36, 60):
            np.testing.assert_allclose(a(0, 0, 500, t), b(0, 0, 500, t))
        constant = SimulationWind(variable=False)
        np.testing.assert_allclose(constant(0, 0, 0, 0), constant(1000, 2000, 500, 60))
        constant.add_gust(10)
        for boundary in (10, 22):
            self.assertLess(np.linalg.norm(constant(0,0,0,boundary+.001)-constant(0,0,0,boundary-.001)), .001)

    def test_invalid_wind_and_thresholds_rejected(self):
        with self.assertRaises(ValueError):
            CellularSimulation(ROUTE, enter_threshold_m=3, exit_threshold_m=10)
        with self.assertRaises(ValueError):
            CellularSimulation(ROUTE, wind=lambda *args: (float('nan'), 0, 0)).step()


if __name__ == '__main__':
    unittest.main()
