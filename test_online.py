import unittest
import numpy as np
from ml_wind.forecast import HORIZONS, ForecastPlan
from ml_wind.online import OnlineWindForecaster, OnlineSimulationAdapter
from cellular_sim import CellularSimulation


class ConstantModel:
    def __init__(self,value): self.value=value
    def predict(self,history):
        return ForecastPlan(np.array(history[-1]),np.full((8,2),self.value),np.ones(8))


class OnlineTests(unittest.TestCase):
    def model(self,shadow=False):
        return OnlineWindForecaster(shadow=shadow,models={'ridge':ConstantModel(1.),'ema':ConstantModel(0.)})

    def test_only_mature_targets_score_and_switch_after_evidence(self):
        model=self.model()
        history=np.zeros((60,2))
        model.update(0.,history)
        model.update(.5,history[-1:])  # gap: discarded; restart below
        model.reset(); model.update(0.,history)
        self.assertEqual(model.mature_pairs,0)
        for t in range(1,80): model.update(float(t),history)
        self.assertEqual(model.active[0],'ema')
        self.assertEqual(model.active[-1],'ridge') # 400s has no matured evidence
        self.assertTrue(all(s['target_timestamp']<=s['t']+1e-7 for s in model.switches))
        self.assertTrue(all(s['latest_scored_origin']<s['t'] for s in model.switches))

    def test_shadow_never_changes_active_and_snapshot_is_fixed(self):
        model=self.model(shadow=True)
        h=np.zeros((60,2))
        for t in range(100): model.update(float(t),h)
        self.assertEqual(model.active,['ridge']*8)
        self.assertGreater(model.mature_pairs,0)
        np.testing.assert_array_equal(model.predict(h).vectors,np.ones((8,2)))
        live=self.model(); snap=live.predict(h)
        for t in range(100): live.update(float(t),h)
        np.testing.assert_array_equal(snap.vectors,np.ones((8,2)))

    def test_delivery_delay_excludes_backdated_forecasts(self):
        model=self.model(); h=np.zeros((60,2))
        model.update(0.,h,received_at=6.)
        self.assertTrue(all(item[0]>6. for item in model.pending))
        self.assertEqual({HORIZONS[item[2]] for item in model.pending},{10,30,60,120,240,400})
        for t in range(1,80): model.update(float(t),h,received_at=t+6.)
        self.assertEqual(len(model.errors['ema'][0]),0)
        self.assertEqual(len(model.errors['ema'][1]),0)
        self.assertTrue(all(s['t']>=s['observation_timestamp']+6. for s in model.switches))

    def test_freeze_and_gap_reset(self):
        model=self.model(); h=np.zeros((60,2))
        for t in range(80): model.update(float(t),h)
        before=(model.mature_pairs,list(model.active),len(model.switches))
        model.set_navigation_available(False)
        for t in range(80,100): model.update(float(t),h+100.)
        self.assertEqual(before,(model.mature_pairs,model.active,len(model.switches)))
        model.set_navigation_available(True)
        model.update(101.,h)
        self.assertEqual(model.active,['ridge']*8)
        self.assertTrue(all(len(q)==0 for q in model.errors['ridge']))

    def test_future_truth_cannot_change_auto_plan_or_estimate(self):
        simulations=[]
        for future in (-8.,8.):
            a=OnlineSimulationAdapter(history=np.tile([0.,2.],(59,1)),timestamps=np.arange(-59.,0.))
            holder={}
            sim=CellularSimulation([[0,0,500],[20000,0,500]],control_mode='persistence',wind_predictor=a,
                wind=lambda x,y,z,t,f=future: (0.,2. if t<90 else f,0.),
                signal_quality=lambda x,y: 1. if holder['sim'].time<70 else (.5 if holder['sim'].time<90 else 0.),
                gnss_available=lambda x,y: holder['sim'].time<90.)
            holder['sim']=sim; sim.step(100.)
            self.assertTrue(a.forecaster.frozen)
            self.assertTrue(all(s['t']<90. for s in a.forecaster.switches))
            simulations.append(sim)
        a,b=simulations
        np.testing.assert_array_equal(a.onboard_plan['wind_schedule'],b.onboard_plan['wind_schedule'])
        np.testing.assert_allclose(a.estimated_xy,b.estimated_xy)
        self.assertGreater(np.linalg.norm(a.actual_xy-b.actual_xy),100.)

    def test_shadow_control_equals_ridge(self):
        from ml_wind.forecast import SimulationForecastAdapter,WindForecaster
        hist=np.tile([0.,2.],(59,1)); stamps=np.arange(-59.,0.)
        results=[]
        for adapter in (OnlineSimulationAdapter(shadow=True,history=hist,timestamps=stamps),
                        SimulationForecastAdapter(WindForecaster('ridge'),history=hist,timestamps=stamps)):
            holder={}
            sim=CellularSimulation([[0,0,500],[20000,0,500]],control_mode='persistence',wind_predictor=adapter,
                wind=lambda *args: (0,2,0),signal_quality=lambda x,y: .5 if holder['sim'].time<40 else 0.,
                gnss_available=lambda x,y: holder['sim'].time<40.)
            holder['sim']=sim;sim.step(100.);results.append(sim)
        np.testing.assert_array_equal(results[0].actual_xy,results[1].actual_xy)
        np.testing.assert_array_equal(results[0].estimated_xy,results[1].estimated_xy)

    def test_gnss_loss_without_cellular_loss_keeps_shadow_identical(self):
        from ml_wind.forecast import SimulationForecastAdapter,WindForecaster
        hist=np.tile([0.,2.],(59,1)); stamps=np.arange(-59.,0.)
        results=[]
        adapters=(OnlineSimulationAdapter(shadow=True,history=hist,timestamps=stamps),
                  SimulationForecastAdapter(WindForecaster('ridge'),history=hist,timestamps=stamps))
        for adapter in adapters:
            holder={}
            sim=CellularSimulation([[0,0,500],[20000,0,500]],control_mode='persistence',wind_predictor=adapter,
                wind=lambda *args: (0,2,0),signal_quality=lambda *args:.2,
                gnss_available=lambda x,y:holder['sim'].time<20.)
            holder['sim']=sim;sim.step(19.)
            sim.step(1.1); count=getattr(adapter.forecaster,'mature_pairs',None)
            sim.step(15.)
            if count is not None:
                self.assertEqual(adapter.forecaster.mature_pairs,count)
                self.assertTrue(adapter.forecaster.frozen)
            results.append(sim)
        np.testing.assert_array_equal(results[0].actual_xy,results[1].actual_xy)
        np.testing.assert_array_equal(results[0].estimated_xy,results[1].estimated_xy)


if __name__=='__main__': unittest.main()
