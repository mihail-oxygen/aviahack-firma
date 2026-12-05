import unittest
from coverage.towers import classification,height_m,feature
class TowersTests(unittest.TestCase):
 def test_no_assumption_that_telecom_is_cellular(self):
  self.assertEqual(classification({'man_made':'mast','tower:type':'communication'}),'telecom_candidate')
  self.assertIsNone(classification({'man_made':'tower','tower:type':'observation'}))
  self.assertEqual(classification({'communication:mobile_phone':'yes'}),'cellular_tagged')
 def test_unknown_range_and_antenna_height(self):
  f=feature('node',1,129,62,{'communication:mobile_phone':'yes','height':'30 m'},'2026-01-01',1,'mapped_node')
  self.assertEqual(f['properties']['structure_height_agl_m'],30)
  for k in ['antenna_height_agl_m','ground_elevation_m','range_m','frequency_mhz']:self.assertIsNone(f['properties'][k])
  self.assertIsNone(height_m('100 ft'))

class BoundaryExtractionTest(unittest.TestCase):
 def test_filters_by_real_polygon_and_keeps_candidates_separate(self):
  import tempfile,json
  from pathlib import Path
  from coverage.towers import extract
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);osm=p/'fixture.osm'
   osm.write_text('''<osm version="0.6">
<node id="1" lon="120" lat="60" version="1"/><node id="2" lon="130" lat="60" version="1"/><node id="3" lon="130" lat="70" version="1"/><node id="4" lon="120" lat="70" version="1"/>
<node id="5" lon="125" lat="65" version="1"><tag k="communication:mobile_phone" v="yes"/></node>
<node id="6" lon="126" lat="66" version="1"><tag k="man_made" v="mast"/><tag k="tower:type" v="communication"/></node>
<node id="7" lon="135" lat="66" version="1"><tag k="communication:mobile_phone" v="yes"/></node>
<way id="10" version="1"><nd ref="1"/><nd ref="2"/><nd ref="3"/><nd ref="4"/><nd ref="1"/></way>
<relation id="20" version="1"><member type="way" ref="10" role="outer"/><tag k="type" v="boundary"/><tag k="boundary" v="administrative"/><tag k="admin_level" v="4"/><tag k="ISO3166-2" v="RU-SA"/></relation>
</osm>''',encoding='utf-8')
   m=extract(osm,p/'out',region_id=20)
   self.assertEqual(m['counts'],{'cellular_tagged':1,'telecom_candidates':1})
   latest=json.loads((p/'out/latest.json').read_text())
   actual=json.loads((p/'out'/latest['geojson']).read_text())
   self.assertEqual(actual['features'][0]['id'],'osm/node/5')
