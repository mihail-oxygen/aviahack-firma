import unittest
import numpy as np
from cellular_sim import CellularSimulation
from scripts.export_energy_trajectories import check, simulate


class GoalTests(unittest.TestCase):
    def test_goal_requires_actual_arrival(self):
        points = np.array([[0., 0., 500.], [1000., 0., 500.]])
        rows, result = simulate('autopilot', points, lambda *p: (0., 10., 0.),
                                lambda *p: (0., 0., 0.), lambda *p: 1., lambda *p: True)
        check(rows, result, 140/3.6)
        self.assertFalse(result['success'])
        self.assertTrue(result['goal_missed'])
        self.assertGreater(result['final_horizontal_error_m'], 10.)

    def test_terminal_leg_uses_measured_position(self):
        sim = CellularSimulation([[0, 0, 500], [1000, 0, 500]],
                                 control_mode='autopilot', goal_tolerance_m=10.)
        sim.actual_xy[:] = (900., 100.)
        sim.estimated_xy[:] = (890., 80.)
        sim._begin_terminal_leg()
        np.testing.assert_allclose(sim.points[0, :2], (890., 80.))


if __name__ == '__main__':
    unittest.main()
