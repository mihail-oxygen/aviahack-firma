import unittest
import numpy as np

from cellular_sim import CellularSimulation
from ml_wind.forecast import WindForecaster, SimulationForecastAdapter
from ml_wind.hybrid_experiment import CONFIGS, choose


class HybridForecastTests(unittest.TestCase):
    def adapter(self, method):
        history = np.column_stack((np.linspace(.2, 1., 60), np.linspace(1., 3., 60)))
        return SimulationForecastAdapter(WindForecaster(method), history=history,
                                         timestamps=np.arange(-59., 1.))

    def simulation(self, control, navigation=None, future=3.):
        holder = {}
        sim = CellularSimulation([[0,0,500],[10000,0,500]], control_mode='persistence',
            wind_predictor=control, navigation_predictor=navigation,
            wind=lambda x,y,z,t: (1., 3. if t < 6 else future, 0.),
            gnss_available=lambda x,y: holder['sim'].time < 6.,
            signal_quality=lambda x,y: .5 if holder['sim'].time < 6 else 0.)
        holder['sim'] = sim
        return sim

    def test_explicit_identical_navigation_preserves_existing_behavior(self):
        original = self.simulation(self.adapter('ridge'))
        explicit = self.simulation(self.adapter('ridge'), self.adapter('ridge'))
        original.step(15.)
        explicit.step(15.)
        np.testing.assert_array_equal(original.actual_xy, explicit.actual_xy)
        np.testing.assert_array_equal(original.estimated_xy, explicit.estimated_xy)

    def test_navigation_plan_is_distinct_and_frozen_from_hidden_future(self):
        a = self.simulation(self.adapter('ridge'), self.adapter('ema'), future=-8.)
        b = self.simulation(self.adapter('ridge'), self.adapter('ema'), future=8.)
        a.step(15.)
        b.step(15.)
        for key in ('wind_schedule','navigation_wind_schedule'):
            np.testing.assert_array_equal(a.onboard_plan[key], b.onboard_plan[key])
        self.assertFalse(np.array_equal(a.onboard_plan['wind_schedule'],
                                       a.onboard_plan['navigation_wind_schedule']))
        np.testing.assert_array_equal(a.estimated_xy, b.estimated_xy)
        self.assertGreater(np.linalg.norm(a.actual_xy-b.actual_xy), 50.)

    def test_both_adapters_receive_identical_observations_and_none_after_loss(self):
        control, nav = self.adapter('ridge'), self.adapter('ema')
        a = self.simulation(control, nav)
        a.step(7.)
        np.testing.assert_array_equal(np.array(control.samples), np.array(nav.samples))
        old_times = list(nav.times)
        a.actual_xy += [100, 500]
        a.step(5.)
        self.assertEqual(list(control.times), old_times)
        self.assertEqual(list(nav.times), old_times)

    def test_selection_rejects_test_and_resolves_accuracy_tie_by_cost(self):
        rows = [dict(split='validation',episode='one',route='straight',rotation_deg=0,
                     outage_s=60,method=name,mae_m=10.,nav_mae_m=10.) for name in CONFIGS]
        costs = {name:dict(inference_median_us=100.,loaded_process_rss_bytes=1000) for name in CONFIGS}
        for row in rows:
            if row['method'] == 'ridge': row['mae_m'] = row['nav_mae_m'] = 5.
            if row['method'] == 'ema': row['mae_m'] = row['nav_mae_m'] = 5.025
        costs['ema']['inference_median_us'] = 10.
        self.assertEqual(choose(rows, costs)['selected'], 'ema')
        rows[0]['split'] = 'test'
        with self.assertRaises(ValueError):
            choose(rows, costs)

    def test_unsupported_navigation_configuration_rejected(self):
        with self.assertRaises(ValueError):
            CellularSimulation([[0,0,500],[10000,0,500]], navigation_predictor=self.adapter('ema'))


if __name__ == '__main__':
    unittest.main()
