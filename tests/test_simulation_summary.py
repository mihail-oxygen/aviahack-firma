"""Checks of source pairing, units, missingness and saved-result aggregation."""
import copy
import csv
import importlib.util
import json
from pathlib import Path
import unittest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('summary',ROOT/'scripts/summarize_simulation.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


class SimulationSummaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source=m.SOURCE
        with (source/'data/routes/forecast_comparison.csv').open(encoding='utf-8-sig',newline='') as f: cls.rows=list(csv.DictReader(f))
        with (source/'data/routes/route.csv').open(encoding='utf-8-sig',newline='') as f: cls.route=list(csv.DictReader(f))
        cls.energy=json.loads((source/'data/routes/energy_trajectories_summary.json').read_text(encoding='utf-8'))
        cls.saved=json.loads((source/'data/routes/forecast_comparison.json').read_text(encoding='utf-8'))
        cls.manifest=json.loads((m.OUT/'source_manifest.json').read_text(encoding='utf-8'))
        cls.report=m.build_report(cls.rows,cls.energy,cls.saved,cls.manifest,cls.route)

    def grid(self): return {r['metric']:r for r in self.report['experiments']['paired_scenario_grid']['metrics']}
    def large(self): return {r['metric']:r for r in self.report['experiments']['existing_route_94km']['metrics']}

    def test_difference_direction(self):
        r=m.metric('endpoint_error_m',100,110,aggregation='test')
        self.assertEqual((r['difference'],r['absolute_difference'],r['improvement_pct']),(10,10,-10))
        self.assertEqual(m.metric('endpoint_error_m',100,90,aggregation='test')['improvement_pct'],10)

    def test_zero_and_counts_have_no_percentage(self):
        self.assertIsNone(m.metric('endpoint_error_m',0,1,aggregation='test')['improvement_pct'])
        self.assertIsNone(m.metric('run_count',8,8,aggregation='test')['improvement_pct'])

    def test_missing_is_not_zero(self):
        self.assertIsNone(self.large()['mean_abs_cross_track_m']['without_firma'])
        self.assertIsNone(self.grid()['actual_path_3d_km']['difference'])
        self.assertIsNone(self.grid()['flight_time_s']['without_firma'])
        self.assertIn('wall-clock',self.grid()['flight_time_s']['missing_reason'])

    def test_duplicate_or_unpaired_flight_rejected(self):
        for rows in (self.rows[:-1],self.rows+[self.rows[0]],self.rows[:-1]+[self.rows[0]]):
            with self.assertRaises(ValueError): m.validate_pairs(rows)

    def test_nonfinite_rejected(self):
        rows=copy.deepcopy(self.rows);rows[0]['mae_m']='nan'
        with self.assertRaises(ValueError):m.validate_pairs(rows)

    def test_source_json_csv_consistency(self):
        saved=copy.deepcopy(self.saved);saved['summary']['autopilot']['mae_m']=0
        with self.assertRaises(ValueError):m.build_report(self.rows,self.energy,saved,self.manifest,self.route)

    def test_global_max_is_not_mean_of_maxima(self):
        r=self.grid()
        self.assertAlmostEqual(r['max_abs_cross_track_m']['without_firma'],330.95168549619046)
        self.assertAlmostEqual(r['max_abs_cross_track_m']['with_firma'],340.58739163833195)
        self.assertAlmostEqual(r['mean_run_max_cross_track_m']['without_firma'],117.10937608955277)

    def test_pair_counts_and_exploratory_mae(self):
        self.assertEqual(self.grid()['run_count']['without_firma'],8)
        self.assertEqual(self.large()['run_count']['without_firma'],1)
        self.assertAlmostEqual(self.grid()['mean_abs_cross_track_m']['improvement_pct'],-4.1233553604,places=7)
        pairs=self.report['experiments']['paired_scenario_grid']['paired_scenarios']
        self.assertEqual(sum(p['metrics'][0]['improvement_pct']>0 for p in pairs),2)

    def test_saved_route_distances_are_km_and_elapsed_is_not_runtime(self):
        r=self.large()
        self.assertAlmostEqual(r['actual_path_3d_km']['without_firma'],97.04903849633032)
        self.assertAlmostEqual(r['actual_path_3d_km']['difference']*1000,-37.27866916432)
        self.assertAlmostEqual(r['flight_time_s']['without_firma'],2349.619999998153)
        self.assertAlmostEqual(r['flight_time_s']['difference'],-.26)
        self.assertNotEqual(r['actual_path_3d_km']['difference'],self.grid()['mean_abs_cross_track_m']['difference'])

    def test_goal_flags_and_route_identity(self):
        energy=copy.deepcopy(self.energy);energy['flights'][0]['success']=True
        with self.assertRaises(ValueError):m.build_report(self.rows,energy,self.saved,self.manifest,self.route)
        energy=copy.deepcopy(self.energy);energy['experiment']['planned_length_m']+=100
        with self.assertRaises(ValueError):m.build_report(self.rows,energy,self.saved,self.manifest,self.route)
        self.assertFalse(self.report['experiments']['existing_route_94km']['success_without_firma'])
        self.assertFalse(self.report['experiments']['existing_route_94km']['success_with_firma'])

    def test_serialized_deliverables_and_handoff(self):
        saved=json.loads((m.OUT/'comparison.json').read_text(encoding='utf-8'))
        self.assertEqual(saved,self.report)
        with (m.OUT/'comparison.csv').open(encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
        missing=next(r for r in rows if r['experiment']=='existing_route_94km' and r['metric']=='mean_abs_cross_track_m')
        self.assertEqual(missing['without_firma'],'')
        handoff=json.loads((m.OUT/'energy_economics_handoff.json').read_text(encoding='utf-8'))
        self.assertFalse(handoff['eligible_for_completed_delivery_comparison'])
        self.assertIsNone(handoff['accepted_economics_route_metrics'])
        self.assertIsNone(handoff['measured_energy_savings_wh'])


if __name__=='__main__':unittest.main()