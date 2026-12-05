import unittest
from coverage.merge import combine
from coverage.scope import load
class MergeTests(unittest.TestCase):
 def test_colocated_different_entities_are_not_merged_as_confirmations(self):
  b=load();p=b.representative_point();f={'type':'Feature','geometry':{'type':'Point','coordinates':[p.x,p.y]},'properties':{'radio':'LTE','mcc':250,'net':1,'area':1,'cell':1,'coverage_status':'unknown'}}
  m={'snapshot':'test','attribution':{'source':'test'}}
  result,counts=combine([('cells','cell_estimate',{'features':[f]},m),('sites','telecom_candidate',{'features':[f]},m)],b)
  self.assertEqual(len(result['features']),2)
  self.assertEqual(counts,{'cell_estimate':1,'telecom_candidate':1})
  self.assertTrue(all(x['properties']['coverage_status']=='unknown' for x in result['features']))
 def test_reject_outside_district(self):
  f={'type':'Feature','geometry':{'type':'Point','coordinates':[0,0]},'properties':{}}
  with self.assertRaises(ValueError):combine([('x','cell_estimate',{'features':[f]},{})],load())
