import unittest
import numpy as np
from archived_wind import ArchivedWind
from cellular_sim import CellularSimulation


class BlackoutTests(unittest.TestCase):
    def test_forecast_does_not_read_future_hour(self):
        prior = ArchivedWind()
        truth = ArchivedWind(truth=True)
        p = (0., 0., 1500.)
        np.testing.assert_allclose(prior(*p, 0), prior(*p, 3500))
        self.assertGreater(np.linalg.norm(truth(*p, 3500)-prior(*p, 3500)), 1.)
        np.testing.assert_allclose(truth(*p, 0), prior(*p, 0))

    def test_no_network_packets_inside_zone_but_onboard_corrects(self):
        def link(x, y): return not (100 < x < 300)
        forecast = lambda *args: (0, 0, 0)
        truth = lambda *args: (0, 3, 0)
        sim = CellularSimulation([[0,0,500],[1000,0,500]],speed_mps=20,
                                 wind=truth,forecast_wind=forecast,link_available=link)
        sim.step(7)
        self.assertFalse(sim.link_up)
        sent = sim.sent
        sim.step(5)
        self.assertEqual(sim.sent, sent)
        self.assertGreater(sim.onboard_commands, 0)
        self.assertLess(abs(sim.error), 20)
        sim.step(10)
        self.assertTrue(sim.link_up)
        self.assertEqual(len(sim.link_transitions), 2)
        self.assertGreater(sim.synchronized_packets, 0)
        self.assertGreater(sim.sent, sent)

    def test_instructions_reach_drone_before_gradual_signal_loss(self):
        def quality(x, y):
            if x < 100:
                return float(np.clip((100-x)/60, 0, 1))
            if x <= 300:
                return 0.
            return float(np.clip((x-300)/60, 0, 1))

        sim = CellularSimulation([[0, 0, 500], [1000, 0, 500]],
                                 speed_mps=20, wind=lambda *args: (0, 3, 0),
                                 forecast_wind=lambda *args: (0, 0, 0),
                                 signal_quality=quality)
        sim.step(7)
        self.assertFalse(sim.link_up)
        self.assertEqual(sim.signal_level, 0)
        self.assertTrue(sim.prediction_started)
        self.assertIsNotNone(sim.onboard_plan)
        names = [entry['event'] for entry in sim.events]
        for event in ('signal_weakening', 'instruction_sent',
                      'instruction_delivered', 'link_lost'):
            self.assertIn(event, names)
        self.assertLess(names.index('instruction_delivered'), names.index('link_lost'))
        self.assertLess(sim.instruction_delivered_time, sim.link_transitions[0][0])


if __name__ == '__main__':
    unittest.main()
