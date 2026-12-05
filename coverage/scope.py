"""Project-wide Kobyaysky boundary, never the similarly named rural settlement."""
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'.vendor'))
def load():
 from shapely.geometry import shape
 config=json.loads((ROOT/'coverage/project_scope.json').read_text(encoding='utf-8'))
 return shape(json.loads((ROOT/config['boundary_file']).read_text(encoding='utf-8'))['geometry'])
def clip_local(output):
 import hashlib,os,tempfile
 from shapely.geometry import Point,mapping
 output=Path(output);pointer=output/'latest.json'
 if not pointer.exists():return None
 latest=json.loads(pointer.read_text());m=json.loads((output/latest['manifest']).read_text(encoding='utf-8'));g=json.loads((output/latest['geojson']).read_text(encoding='utf-8'))
 boundary=load();g['features']=[f for f in g['features'] if boundary.covers(Point(*f['geometry']['coordinates']))]
 digest=hashlib.sha256(json.dumps({'data':g,'source_url':m.get('source_url'),'source_sha256':m.get('sha256'),'revision':m.get('revision')},sort_keys=True).encode()).hexdigest()[:16]+'-1399832'
 dest=output/digest
 m.update(region='Kobyaysky district',osm_relation_id=1399832,bbox=list(boundary.bounds),area_kind='osm_administrative_boundary',counts=dict(m.get('counts',{}),cells=len(g['features'])),scope_boundary='coverage/data/kobyaysky_boundary.geojson')
 if not dest.exists():
  stage=Path(tempfile.mkdtemp(prefix='.scope-',dir=output))
  try:
   (stage/'cells.geojson').write_text(json.dumps(g,ensure_ascii=False),encoding='utf-8')
   (stage/'manifest.json').write_text(json.dumps(m,ensure_ascii=False,indent=2),encoding='utf-8')
   (stage/'boundary.geojson').write_text(json.dumps({'type':'Feature','geometry':mapping(boundary),'properties':{'osm_relation_id':1399832}}),encoding='utf-8')
   stage.rename(dest)
  finally:
   if stage.exists():
    import shutil
    shutil.rmtree(stage)
 else:
  m=json.loads((dest/'manifest.json').read_text(encoding='utf-8'))
 p=output/'latest.json.tmp';p.write_text(json.dumps({'snapshot':digest,'manifest':digest+'/manifest.json','geojson':digest+'/cells.geojson','boundary':digest+'/boundary.geojson'}),encoding='utf-8');os.replace(p,pointer)
 return m
