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
        self.assertAlmostEqual(np.linalg.norm(truth(*p, 0)), 5., places=6)
        self.assertGreater(np.dot(truth(*p, 0), prior(*p, 0)), 0.)

    def test_prescribed_wind_speed_is_smooth_and_bounded(self):
        wind = ArchivedWind(truth=True)
        p = (0., 0., 1500.)
        self.assertAlmostEqual(np.linalg.norm(wind(*p, 60)), 10., places=6)
        self.assertAlmostEqual(np.linalg.norm(wind(*p, 180)), 0., places=6)
        samples = [wind(*p, t) for t in np.arange(0, 481, .5)]
        self.assertTrue(all(np.linalg.norm(v) <= 10.+1e-8 for v in samples))
        self.assertLess(max(np.linalg.norm(b-a) for a,b in zip(samples, samples[1:])), .1)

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

    def test_offline_turns_are_fixed_before_unknown_wind(self):
        def quality(x, y):
            if x < 300:
                return float(np.clip((300-x)/100, 0, 1))
            return 0. if x < 700 else 1.

        flights = []
        for hidden_wind in (3., 10.):
            wind = lambda x,y,z,t,hidden_wind=hidden_wind: (0., 3. if x < 300 else hidden_wind, 0.)
            sim = CellularSimulation([[0,0,500],[1000,0,500]], speed_mps=20,
                                     wind=wind, forecast_wind=lambda *args: (0,0,0),
                                     signal_quality=quality)
            sim.step(25)
            self.assertFalse(sim.link_up)
            self.assertFalse(sim.active)
            self.assertGreater(len(sim.onboard_plan['turn_schedule']), 2)
            self.assertGreater(sim.onboard_commands, 1)
            self.assertNotEqual(sim.command, 0.)
            self.assertTrue(all(e.get('scheduled') for e in sim.events if e['event']=='onboard_command'))
            flights.append(sim)
        self.assertEqual(flights[0].onboard_plan['turn_schedule'], flights[1].onboard_plan['turn_schedule'])
        self.assertAlmostEqual(flights[0].command, flights[1].command)
        self.assertGreater(abs(flights[1].error-flights[0].error), 40.)


if __name__ == '__main__':
    unittest.main()
