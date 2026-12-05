import unittest
import numpy as np
from cellular_sim import CellularSimulation


ROUTE = [[0, 0, 500], [2000, 0, 500]]


def quality(x, y):
    return float(np.clip((200-x)/100, 0, 1)) if x < 200 else 0. if x < 800 else 1.


class ForecastModelTests(unittest.TestCase):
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
