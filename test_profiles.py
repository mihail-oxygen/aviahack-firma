import unittest
import numpy as np
from cellular_sim import CellularSimulation
from ml_wind.forecast import simulation_profile


class ProfileTests(unittest.TestCase):
    def test_default_and_explicit_profiles_use_trained_interface(self):
        for requested, expected in ((None,'ridge'),('ridge','ridge'),('ema','ema'),('auto','auto'),('shadow','shadow'),('blend','blend')):
            name, options = simulation_profile(requested, environ={})
            self.assertEqual(name, expected)
            self.assertEqual(options['control_mode'], 'persistence')
            self.assertEqual(options['wind_predictor'].forecaster.method, expected)

    def test_explicit_profile_overrides_environment_and_legacy_modes_remain(self):
        env = {'AVIAHACK_FORECAST_PROFILE':'ema', 'AVIAHACK_CONTROL_MODE':'autopilot'}
        self.assertEqual(simulation_profile('ridge',env)[0], 'ridge')
        self.assertEqual(simulation_profile(environ=env)[0], 'ema')
        name, options = simulation_profile(environ={'AVIAHACK_CONTROL_MODE':'ema'})
        self.assertEqual(name, 'archive:ema')
        self.assertEqual(options, {'control_mode':'ema'})
        with self.assertRaises(ValueError):
            simulation_profile('wrong',{})

    def test_both_profiles_deliver_plan_before_dual_loss_and_reset_history(self):
        for name in ('ridge','ema','blend'):
            _, options = simulation_profile(name,{})
            holder={}
            sim=CellularSimulation([[0,0,500],[10000,0,500]], **options,
                wind=lambda *args: (0.,2.,0.),
                gnss_available=lambda x,y: holder['sim'].time < 90.,
                signal_quality=lambda x,y: 1. if holder['sim'].time < 70. else
                    (.5 if holder['sim'].time < 90. else 0.))
            holder['sim']=sim
            sim.step(95.)
            self.assertEqual(len(sim.wind_predictor.samples),60)
            self.assertIsNotNone(sim.wind_predictor.plan)
            self.assertIsNotNone(sim.onboard_plan)
            self.assertTrue(any(e['event']=='instruction_delivered' and e['t']<90. for e in sim.events))
            before=list(sim.wind_predictor.times)
            sim.actual_xy += [200,200]
            sim.step(1.)
            self.assertEqual(list(sim.wind_predictor.times),before)
            sim.reset()
            self.assertEqual(len(sim.wind_predictor.samples),0)
            self.assertIsNone(sim.wind_predictor.plan)


if __name__=='__main__':
    unittest.main()
