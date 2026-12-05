import unittest
import numpy as np
from ml_wind.compare_flights import FrozenPrior

class FlightAdapterTests(unittest.TestCase):
 def test_short_hold_cannot_use_future_hour_prediction(self):
  a=FrozenPrior([1,2],[[3,4],[5,6],[7,8]])
  b=FrozenPrior([1,2],[[-3,-4],[-5,-6],[-7,-8]])
  for t in (0,100,420,3599):np.testing.assert_equal(a(0,0,500,t),b(900,800,400,t))
  np.testing.assert_equal(a(0,0,500,3600),[3,4,0])
 def test_linear_is_explicit_assumption(self):
  f=FrozenPrior([0,0],[[2,4],[4,8],[6,12]],True)
  np.testing.assert_equal(f(0,0,500,1800),[1,2,0])
  with self.assertRaises(ValueError):f(0,0,500,22000)
if __name__=='__main__':unittest.main()
