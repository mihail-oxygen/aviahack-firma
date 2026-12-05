import unittest
import numpy as np
from cellular_sim import CellularSimulation


ROUTE = [[0, 0, 500], [2000, 0, 500]]


def quality(x, y):
    return float(np.clip((200-x)/100, 0, 1)) if x < 200 else 0. if x < 800 else 1.


class ForecastModelTests(unittest.TestCase):
    def test_cellular_and_gnss_fail_independently(self):
        sim = CellularSimulation(ROUTE, speed_mps=20, control_mode='autopilot',
                                 signal_quality=lambda x,y: 0. if 100 < x < 300 else 1.,
                                 gnss_available=lambda x,y: not (500 < x < 700))
        sim.step(40)
        self.assertEqual(len(sim.link_transitions), 2)
        self.assertEqual(len(sim.gnss_transitions), 2)
        self.assertLess(sim.link_transitions[0][0], sim.gnss_transitions[0][0])

    def test_hidden_wind_does_not_reveal_truth_during_dual_loss(self):
        flights = []
        for later in (3., 9.):
            sim = CellularSimulation(ROUTE, speed_mps=20, control_mode='autopilot',
                                     wind=lambda x,y,z,t,later=later: (0, 3. if x < 100 else later, 0),
                                     signal_quality=lambda x,y: 0. if x >= 100 else 1.,
                                     gnss_available=lambda x,y: x < 100)
            sim.step(25)
            flights.append(sim)
        self.assertAlmostEqual(flights[0].command, flights[1].command, places=6)
        np.testing.assert_allclose(flights[0].estimated_xy, flights[1].estimated_xy, atol=1e-6)
        self.assertGreater(abs(flights[0].error-flights[1].error), 30.)
        self.assertGreater(np.linalg.norm(flights[1].estimated_xy-flights[1].actual_xy), 30.)

    def test_onboard_autopilot_corrects_without_cellular(self):
        sim = CellularSimulation(ROUTE, speed_mps=20, wind=lambda *p: (0, 3, 0),
                                 signal_quality=lambda *p: 0., control_mode='autopilot')
        sim.step(30)
        self.assertFalse(sim.link_up)
        self.assertLess(abs(sim.error), 5.)
        self.assertEqual(sim.sent, 0)

    def test_forecast_uses_meteo_and_uncertainty_grows(self):
        sim = CellularSimulation(ROUTE, speed_mps=20, wind=lambda *p: (0, 3, 0),
                                 forecast_wind=lambda x,y,z,t: (0, 1+x/1000, 0),
                                 signal_quality=quality, control_mode='kalman')
        sim.step(12)
        plan = sim.onboard_plan
        self.assertIsNotNone(plan)
        self.assertEqual(plan['method'], 'kalman')
        self.assertGreater(plan['wind_schedule'][-1][2], plan['wind_schedule'][0][2])
        self.assertNotEqual(plan['wind_schedule'][0][1], plan['wind_schedule'][-1][1])

    def test_hidden_future_cannot_change_uploaded_plan(self):
        plans = []
        positions = []
        for later in (3., 9.):
            sim = CellularSimulation(
                ROUTE, speed_mps=20,
                wind=lambda x,y,z,t,later=later: (0, 3. if x < 200 else later, 0),
                forecast_wind=lambda *p: (0, 2, 0), signal_quality=quality,
                control_mode='ema')
            sim.step(13)
            plans.append(sim.onboard_plan['wind_schedule'])
            sim.step(15)
            positions.append(sim.position.copy())
        self.assertEqual(plans[0], plans[1])
        self.assertGreater(np.linalg.norm(positions[0]-positions[1]), 20.)


if __name__ == '__main__':
    unittest.main()
