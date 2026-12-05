import json,tempfile,unittest
from pathlib import Path
import numpy as np
from pyproj import Transformer
from coverage_field import PointCoverage,LOCAL_CRS

class PointCoverageTests(unittest.TestCase):
 def make_field(self):
  directory=tempfile.TemporaryDirectory();self.addCleanup(directory.cleanup)
  inverse=Transformer.from_crs(LOCAL_CRS,4326,always_xy=True)
  features=[]
  for x,q in ((0.,0.),(1000.,1.)):
   features.append(dict(type='Feature',geometry=dict(type='Point',coordinates=inverse.transform(x,0)),properties=dict(data_kind='synthetic',height_agl_m=100.,signal_quality=q)))
  path=Path(directory.name)/'points.geojson';path.write_text(json.dumps(dict(type='FeatureCollection',features=features)),encoding='utf-8')
  return PointCoverage(path)
 def test_neighbourhood_is_smoothed_and_unknown_is_distinct(self):
  field=self.make_field()
  self.assertGreater(field.quality(0,0),0.)
  self.assertLess(field.quality(1000,0),1.)
  self.assertLess(field.quality(0,0),field.quality(1000,0))
  self.assertIsNone(field.quality(10000,10000))
  self.assertEqual(field(10000,10000),0.)  # explicit conservative policy
 def test_transition_is_continuous(self):
  field=self.make_field()
  samples=[field.quality(x,0) for x in np.linspace(0,1000,1001)]
  self.assertTrue(all(0<=q<=1 for q in samples))
  self.assertLess(max(abs(a-b) for a,b in zip(samples,samples[1:])),.01)
  self.assertGreater(field.quality(600,0),field.quality(400,0))
 def test_committed_points_use_same_projection(self):
  field=PointCoverage()
  self.assertEqual(len(field.samples),5140)
  source=json.loads(field.path.read_text(encoding='utf-8'))
  first=source['features'][0]['properties']
  np.testing.assert_allclose(field.samples[0,:2],[first['display_x_m'],first['display_y_m']],atol=1e-5)
  self.assertEqual(field.samples[0,2],0.)
  self.assertTrue(0<=field.quality(*field.samples[0,:2])<=1)
if __name__=='__main__':unittest.main()
