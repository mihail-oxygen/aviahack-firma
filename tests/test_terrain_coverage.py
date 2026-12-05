import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import rasterio
from rasterio.transform import from_origin

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('overlay',ROOT/'scripts/visualize_terrain_coverage.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


def feature(lon=130.25,lat=65.75,status='available'):
 return {'type':'Feature','geometry':{'type':'Point','coordinates':[lon,lat]},
         'properties':{'data_kind':'synthetic','cell_id':'test','layers':[
          {'height_agl_m':100.,'link_status':status,'signal_quality':.8},
          {'height_agl_m':200.,'link_status':'unavailable','signal_quality':0.}]}}


class OverlayTests(unittest.TestCase):
 def test_lon_lat_order_and_height_layer(self):
  lon,lat,p=m.decode_feature(feature(),200)
  self.assertEqual((lon,lat),(130.25,65.75));self.assertEqual(p['overlay_status'],'unavailable')
  self.assertNotIn('layers',p)

 def test_reference_never_implies_coverage(self):
  f=feature();f['properties']['source_layer']='historical_cells'
  _,_,p=m.decode_feature(f,100,reference=True)
  self.assertEqual(p['overlay_status'],'reference');self.assertEqual(p['source_layer'],'historical_cells')

 def test_no_height_interpolation(self):
  with self.assertRaises(ValueError):m.decode_feature(feature(),150)

 def test_bad_values_and_unknown_status_rejected(self):
  for f in (feature(float('nan'),65),feature(status='unknown')):
   with self.assertRaises(ValueError):m.decode_feature(f,100)
  f=feature();f['properties']['layers'][0]['signal_quality']=2
  with self.assertRaises(ValueError):m.decode_feature(f,100)

 def test_real_point_without_status_stays_unknown(self):
  f={'type':'Feature','geometry':{'type':'Point','coordinates':[130.3,65.4]},'properties':{'range':1000}}
  self.assertEqual(m.decode_feature(f,100)[2]['overlay_status'],'reference')

 def test_dem_clip_nodata_boundary_and_projection(self):
  with tempfile.TemporaryDirectory(prefix='firma-overlay-test-') as name:
   root=Path(name);dem=root/'dem.tif'
   with rasterio.open(dem,'w',driver='GTiff',width=2,height=2,count=1,dtype='float32',crs='EPSG:4326',transform=from_origin(130,66,.5,.5),nodata=-9999) as ds:
    ds.write(np.array([[100,-9999],[300,400]],dtype='float32'),1)
   boundary={'type':'Polygon','coordinates':[[[130,65.5],[131,65.5],[131,66],[130,66],[130,65.5]]]}
   bp=root/'boundary.geojson';bp.write_text(json.dumps(boundary))
   cp=root/'coverage.geojson'; cp.write_text(json.dumps({'type':'FeatureCollection','features':[
     feature(),feature(130.75,65.75),feature(130.25,65.25),feature(129,65.75)]}))
   rp=root/'reference.geojson';r=feature();r['properties']={'source_layer':'historical_cells','coverage_status':'unknown'}
   rp.write_text(json.dumps({'type':'FeatureCollection','features':[r]}))
   data,report=m.prepare_overlay(dem,cp,rp,bp,100,35)
   self.assertEqual(report['counts']['coverage'],{'total':4,'outside_dem':1,'outside_district':1,'nodata':1,'displayed':1})
   self.assertEqual(report['status_counts'],{'available':1,'reference':1})
   p=data['features'][0]['properties'];self.assertEqual(p['display_z_m'],135)
   self.assertEqual(p['height_agl_m'],100);self.assertEqual(data['features'][0]['geometry']['coordinates'],[130.25,65.75])
   self.assertEqual(data['features'][1]['properties']['source_layer'],'historical_cells')
   self.assertFalse(report['coverage_recomputed'])
   from pyproj import Transformer
   inverse=Transformer.from_crs(report['local_crs'],4326,always_xy=True)
   lon,lat=inverse.transform(p['display_x_m'],p['display_y_m'])
   self.assertAlmostEqual(lon,130.25,places=8);self.assertAlmostEqual(lat,65.75,places=8)
   bp.write_text(json.dumps({'type':'FeatureCollection','features':[{'type':'Feature','geometry':boundary,'properties':{}}]}))
   self.assertEqual(len(m.prepare_overlay(dem,cp,rp,bp)[0]['features']),2)
   for height,offset in [(float('nan'),35),(100,-1)]:
    with self.assertRaises(ValueError):m.prepare_overlay(dem,cp,rp,bp,height,offset)


if __name__=='__main__':unittest.main()