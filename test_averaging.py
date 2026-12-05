import unittest
import numpy as np
from ml_wind.averaging import AveragingWindForecaster
from ml_wind.forecast import ForecastPlan, SimulationForecastAdapter
from cellular_sim import CellularSimulation


class Dummy:
    def __init__(self,v,s): self.v,self.s=v,s
    def predict(self,h): return ForecastPlan(h[-1].copy(),np.tile(self.v,(8,1)),np.full(8,self.s))


class AveragingTests(unittest.TestCase):
    def test_components_and_uncertainty_are_convex_without_independence_assumption(self):
        models={'ridge':Dummy([2.,-4.],3.),'ema':Dummy([-2.,4.],1.)}
        h=np.zeros((60,2))
        for w in (0.,.25,.5,.75,1.):
            p=AveragingWindForecaster(w,models).predict(h)
            np.testing.assert_allclose(p.vectors,np.tile([4*w-2,4-8*w],(8,1)))
            np.testing.assert_allclose(p.sigma,1+2*w)
        for w in (-.1,1.1,float('nan')):
            with self.assertRaises(ValueError): AveragingWindForecaster(w)

    def test_real_endpoints_match_existing_models_and_inputs_are_not_modified(self):
        h=np.column_stack((np.linspace(-2,1,60),np.linspace(3,0,60)))
        original=h.copy(); m=AveragingWindForecaster(.5)
        r=m.models['ridge'].predict(h); e=m.models['ema'].predict(h)
        for weight,expected in ((1,r),(0,e)):
            p=AveragingWindForecaster(weight,m.models).predict(h)
            np.testing.assert_array_equal(p.vectors,expected.vectors)
            np.testing.assert_array_equal(p.sigma,expected.sigma)
        np.testing.assert_array_equal(h,original)

    def test_uploaded_average_is_independent_of_hidden_future(self):
        sims=[]
        for future in (-8.,8.):
            adapter=SimulationForecastAdapter(AveragingWindForecaster(.5),
                history=np.tile([0.,2.],(59,1)),timestamps=np.arange(-59.,0.))
            holder={}
            s=CellularSimulation([[0,0,500],[10000,0,500]],control_mode='persistence',wind_predictor=adapter,
                wind=lambda x,y,z,t,f=future:(0.,2. if t<15 else f,0.),
                signal_quality=lambda x,y:.5 if holder['s'].time<15 else 0.,
                gnss_available=lambda x,y:holder['s'].time<15.)
            holder['s']=s;s.step(30);sims.append(s)
        np.testing.assert_array_equal(sims[0].onboard_plan['wind_schedule'],sims[1].onboard_plan['wind_schedule'])
        np.testing.assert_allclose(sims[0].estimated_xy,sims[1].estimated_xy)
        self.assertGreater(np.linalg.norm(sims[0].actual_xy-sims[1].actual_xy),100.)

    def test_weight_choice_uses_validation_only(self):
        from ml_wind.averaging_experiment import choose
        rows=[dict(split='validation',episode='one',route='straight',rotation_deg=0,outage_s=60,
                   method=n,mae_m=m,nav_mae_m=m) for n,m in (
                       ('ridge',10),('ema',12),('blend25',9),('blend50',8),('blend75',8.5))]
        self.assertEqual(choose(rows)['ridge_weight'],.5)
        rows[0]['split']='test'
        with self.assertRaises(ValueError):choose(rows)


if __name__=='__main__': unittest.main()
