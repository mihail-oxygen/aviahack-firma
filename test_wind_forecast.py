import json
import unittest

import numpy as np

from cellular_sim import CellularSimulation
from ml_wind.direction_metrics import direction_errors
from ml_wind.forecast import (ARTIFACTS, HORIZONS, METHODS, WindForecaster,
                              SimulationForecastAdapter, validation_choice)
from ml_wind.long_horizon_experiment import ScalarMetrics
from ml_wind.review_experiment import block_interval


class UnifiedForecastTests(unittest.TestCase):
    def setUp(self):
        self.history = np.column_stack((np.linspace(.2, 1., 60), np.linspace(-1., .3, 60)))

    def assert_forecaster_contract(self, method):
        model = WindForecaster(method)
        plan = model.predict(self.history)
        self.assertEqual(plan.vectors.shape, (len(HORIZONS), 2))
        self.assertTrue(np.isfinite(plan.vectors).all())
        np.testing.assert_allclose(plan.at(0)[0], self.history[-1])
        np.testing.assert_allclose(plan.at(400)[0], plan.vectors[-1])
        for horizon in (-1, 401, float('nan')):
            with self.assertRaises(ValueError):
                plan.at(horizon)
        with self.assertRaises(ValueError):
            model.predict(self.history[:-1])

    def test_angular_denominator_does_not_depend_on_prediction(self):
        target = np.array([[1., 0.], [0., 1.], [0., 0.]])
        for prediction in (target.copy(), np.zeros_like(target)):
            metric = ScalarMetrics()
            metric.add(target, prediction)
            self.assertEqual(metric.report()['direction_examples'], 2)
        error, valid, undefined = direction_errors(target, np.zeros_like(target))
        self.assertEqual(int(undefined.sum()), 2)
        np.testing.assert_array_equal(error[valid], [180., 180.])

    def test_selection_reads_validation_only(self):
        report = json.loads((ARTIFACTS/'results.json').read_text(encoding='utf-8'))
        chosen, scores = validation_choice(report)
        self.assertEqual(chosen, 'ridge')
        report['test_metrics'] = {'catboost': 'arbitrary poisoned test'}
        self.assertEqual(validation_choice(report), (chosen, scores))

    def test_all_methods_have_same_shape_and_reject_bad_history(self):
        for method in METHODS:
            if method == 'catboost' and not (ARTIFACTS/'catboost_depth_5.cbm').is_file():
                continue
            with self.subTest(method=method):
                self.assert_forecaster_contract(method)

    @unittest.skipUnless(
        (ARTIFACTS/'catboost_depth_5.cbm').is_file(),
        "Optional CatBoost binary is excluded from the final repository tree",
    )
    def test_catboost_method_contract_when_model_is_available(self):
        self.assert_forecaster_contract('catboost')

    def test_plan_is_snapshot_and_sensor_rotation_is_explicit(self):
        history = self.history.copy()
        adapter = SimulationForecastAdapter(WindForecaster('persistence'), 90,
            history, np.arange(-59., 1.))
        adapter.prepare()
        before = adapter.at(5., np.array([0., 1., 0.]))
        self.assertAlmostEqual(before[0], history[-1, 0])
        history[:] = 100.
        adapter.observe(1., [1000., 1000.])
        self.assertEqual(adapter.at(5., np.array([0., 1., 0.])), before)
        adapter.reset()
        adapter.prepare()
        self.assertEqual(adapter.at(5., np.array([0., 1., 0.])), before)

    def test_gap_cannot_be_treated_as_consecutive_history(self):
        adapter = SimulationForecastAdapter(WindForecaster('ridge'), history=self.history,
            timestamps=np.arange(60.))
        adapter.observe(65., [1., 2.])
        adapter.prepare()
        self.assertIsNone(adapter.plan)
        self.assertEqual(len(adapter.samples), 1)

    def test_bootstrap_is_paired_and_reproducible(self):
        counts = np.array([10, 20, 10, 30, 20])
        a = counts*.3
        result = block_interval(a, a+counts*.1, counts)
        self.assertAlmostEqual(result['difference_mps'], -.1)
        np.testing.assert_allclose(result['ci95_mps'], [-.1, -.1])
        self.assertEqual(result, block_interval(a, a+counts*.1, counts))

    def test_hidden_state_does_not_reach_predictor_without_gnss(self):
        class Spy:
            def reset(self): self.observations = []
            def observe(self, stamp, wind): self.observations.append((stamp, wind.copy()))
            def prepare(self): pass
            def at(self, timestamp, normal): return 0., 2.
        spy = Spy()
        holder = {}
        sim = CellularSimulation([[0,0,500], [10000,0,500]], wind_predictor=spy,
            control_mode='persistence', wind=lambda *args: (0,3,0),
            gnss_available=lambda x,y: holder['sim'].time < 5,
            signal_quality=lambda x,y: .5 if holder['sim'].time < 5 else 0.)
        holder['sim'] = sim
        sim.step(4.)
        self.assertGreater(len(spy.observations), 0)
        sim.step(3.)  # allow any pre-outage packet already in transit
        before = len(spy.observations)
        estimate = sim.estimated_xy.copy()
        sim.actual_xy += [100., 500.]
        sim.step(1.)
        self.assertEqual(len(spy.observations), before)
        self.assertLess(np.linalg.norm(sim.estimated_xy-estimate), 50.)

    def test_different_hidden_futures_cannot_change_uploaded_ml_plan(self):
        simulations = []
        for later_wind in (-8., 8.):
            adapter = SimulationForecastAdapter(WindForecaster('ridge'),
                history=np.tile([0., 2.], (60, 1)), timestamps=np.arange(-59., 1.))
            holder = {}
            sim = CellularSimulation([[0,0,500], [10000,0,500]], control_mode='persistence',
                wind_predictor=adapter,
                wind=lambda x,y,z,t, later=later_wind: (0., 2. if t < 6 else later, 0.),
                gnss_available=lambda x,y: holder['sim'].time < 6.,
                signal_quality=lambda x,y: .5 if holder['sim'].time < 6 else 0.)
            holder['sim'] = sim
            sim.step(12.)
            self.assertIsNotNone(sim.onboard_plan)
            simulations.append(sim)
        a, b = simulations
        np.testing.assert_array_equal(a.onboard_plan['wind_schedule'], b.onboard_plan['wind_schedule'])
        np.testing.assert_allclose(a.estimated_xy, b.estimated_xy, atol=1e-8)
        self.assertGreater(np.linalg.norm(a.actual_xy-b.actual_xy), 50.)


if __name__ == '__main__':
    unittest.main()
