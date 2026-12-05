import unittest
import numpy as np
from ml_wind.model import features,OfflineWindForecast,chronological_split
from pathlib import Path

class WindMLTests(unittest.TestCase):
 def test_no_targets_cross_split_boundary(self):
  self.assertIsNone(chronological_split(2023,2024))
  self.assertIsNone(chronological_split(2024,2025))
  self.assertEqual(chronological_split(2025,2025),'test')

 def test_features_use_only_supplied_history(self):
  h=np.arange(50.).reshape(25,2)
  x=features(h,'2025-01-01T00:00:00Z',65.,130.)
  np.testing.assert_array_equal(x[:2],h[-1])
  np.testing.assert_array_equal(x[12:14],h[0])
  with self.assertRaises(ValueError):features(h[:-1],'2025-01-01',65.,130.)
 def test_frozen_interface_needs_no_live_truth(self):
  p=Path('ml_wind/artifacts')
  if not (p/'results.json').exists():self.skipTest('Run training first')
  model=OfflineWindForecast(p)
  hist=np.ones((25,2))
  a=model.predict(hist,'2025-01-01T00:00:00Z',65.,130.)
  self.assertEqual(a.shape,(3,2));self.assertTrue(np.isfinite(a).all())
  field=model.freeze(hist,'2025-01-01T00:00:00Z',65.,130.)
  np.testing.assert_allclose(field(0,0,500,3600)[:2],a[0])
  np.testing.assert_allclose(field(100,200,1000,3600),field(0,0,500,3600))
  with self.assertRaises(ValueError):field(0,0,0,22000)
if __name__=='__main__':unittest.main()
