import unittest
from pathlib import Path
import json
import numpy as np
from ml_wind.second_model import sensor_vectors,features,examples,HORIZONS,SecondWindForecast,source_segments

ROOT=Path(__file__).parent
MANIFEST=ROOT/'data/raw/high_frequency_wind/manifest.json'
RAW_FILES_AVAILABLE=(MANIFEST.is_file() and all(
    (ROOT/item['local_file']).is_file()
    for item in json.loads(MANIFEST.read_text(encoding='utf-8')).get('selected_raw_files', [])
))

class SecondWindTests(unittest.TestCase):
 def test_vector_average_wraps_angles(self):
  uv=sensor_vectors([1,1],[359,1]);mean=uv.mean(axis=0)
  self.assertLess(mean[0],-.99);self.assertAlmostEqual(mean[1],0.,places=6)
 def test_future_changes_targets_not_features(self):
  values=np.arange(2000.).reshape(1000,2)
  x,y,h,origin=examples(values)
  altered=values.copy();altered[60:]+=1000
  xx,yy,_,_=examples(altered)
  np.testing.assert_equal(x[0],xx[0]);self.assertFalse(np.array_equal(y[0],yy[0]))
  self.assertEqual(origin[0],59);self.assertEqual(len(x),541)
  np.testing.assert_equal(y[0],values[59+np.array(HORIZONS)].ravel())
 @unittest.skipUnless(RAW_FILES_AVAILABLE,'Optional Zenodo 10 Hz source CSVs are archived outside the repository')
 def test_sessions_chronological_separate(self):
  sessions=source_segments(ROOT)
  self.assertEqual(len(sessions),3)
  for (_,a),(_,b) in zip(sessions,sessions[1:]):self.assertLess(a.index[-1],b.index[0])
  self.assertEqual(sum(len(s) for _,s in sessions),3177)
 def test_freeze_is_offline_and_bounded(self):
  model=SecondWindForecast('ml_wind/second_artifacts')
  h=np.ones((60,2));p=model.predict(h);f=model.freeze(h)
  self.assertEqual(p.shape,(5,2));self.assertTrue(np.isfinite(p).all())
  np.testing.assert_allclose(f(0,0,500,30)[:2],p[0])
  np.testing.assert_equal(f(100,300,800,400),f(0,0,500,400))
  with self.assertRaises(ValueError):f(0,0,500,401)
  with self.assertRaises(ValueError):features(h[:-1])
if __name__=='__main__':unittest.main()
