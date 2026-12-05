import json,tempfile,unittest
from pathlib import Path
from coverage.scope import load,clip_local
from coverage.manage import import_csv,FIELDS
class ScopeTests(unittest.TestCase):
 def test_no_outside_point_is_published(self):
  from shapely.geometry import Point
  district=load();inside=district.representative_point()
  self.assertFalse(district.covers(Point(129.7,62)))
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);f=p/'input.csv'
   def row(lon,lat,cell):return f'LTE,250,1,1,{cell},0,{lon},{lat},100,2,1,1,2,0'
   f.write_text(','.join(FIELDS)+'\n'+row(inside.x,inside.y,1)+'\n'+row(129.7,62,2)+'\n')
   import_csv(f,p/'out',[105,55,163,77],{},in_scope=lambda x,y:district.covers(Point(x,y)))
   m=clip_local(p/'out');self.assertEqual(m['counts']['cells'],1)
   current=json.loads((p/'out/latest.json').read_text())
   g=json.loads((p/'out'/current['geojson']).read_text())
   self.assertEqual(len(g['features']),1)
