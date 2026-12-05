"""Combine cell estimates and mapped structures, without inferring coverage."""
import hashlib,json,os,tempfile,shutil
from datetime import datetime,timezone
from pathlib import Path
from coverage.scope import load
ROOT=Path(__file__).resolve().parents[1]

def combine(sources,boundary):
 from shapely.geometry import Point
 result=[];seen=set();counts={}
 for label,kind,collection,manifest in sources:
  for original in collection['features']:
   f=json.loads(json.dumps(original));coords=f['geometry']['coordinates']
   if f['geometry']['type']!='Point' or not boundary.covers(Point(*coords)):raise ValueError('Non-point or out-of-district input')
   props=f['properties']
   raw_id=f.get('id') or ':'.join(str(props.get(k,'')) for k in ['radio','mcc','net','area','cell'])
   ident=label+':'+str(raw_id)
   if ident in seen:continue
   seen.add(ident);f['id']=ident
   props.update(record_kind=kind,source_layer=label,source_snapshot=manifest['snapshot'],source_attribution=manifest['attribution'])
   result.append(f);counts[kind]=counts.get(kind,0)+1
 return {'type':'FeatureCollection','scope':'Kobyaysky district','coverage_semantics':'Points are not observed service availability or coverage polygons','features':result},counts

def main():
 base=ROOT/'data/coverage';sources=[];inputs=[]
 for folder,label,key,kind in [('historical','historical_cells','geojson','cell_estimate'),('towers','mapped_cellular','geojson','mapped_cellular_structure'),('towers','telecom_candidates','candidates','telecom_candidate')]:
  p=base/folder;latest=json.loads((p/'latest.json').read_text(encoding='utf-8'));m=json.loads((p/latest['manifest']).read_text(encoding='utf-8'));g=json.loads((p/latest[key]).read_text(encoding='utf-8'))
  sources.append((label,kind,g,m));inputs.append({'layer':label,'manifest':str((p/latest['manifest']).relative_to(ROOT)).replace('\\','/'),'snapshot':m['snapshot'],'attribution':m['attribution']})
 boundary=load();data,counts=combine(sources,boundary)
 payload=json.dumps(data,ensure_ascii=False).encode('utf-8');digest=hashlib.sha256(payload).hexdigest();out=base/'combined';out.mkdir(exist_ok=True);dest=out/digest[:16]
 manifest={'snapshot':'Combined: historical cells + OSM structures','region':'Kobyaysky district','area_kind':'osm_administrative_boundary','bbox':list(boundary.bounds),'counts':counts,'sha256':digest,'created_at':datetime.now(timezone.utc).isoformat(),'inputs':inputs,'description':'Архив сот до 2020 года + сооружения OSM 2026 года; не карта покрытия.','attribution':{'text':'OpenCellID: CC BY-SA 4.0; © OpenStreetMap contributors: ODbL 1.0; attribution retained per record','source':'https://opencellid.org ; https://www.openstreetmap.org','license':'CC BY-SA 4.0 / ODbL 1.0, see source_attribution','mirror':'ClickHouse / Geofabrik'}}
 if not dest.exists():
  stage=Path(tempfile.mkdtemp(prefix='.merge-',dir=out))
  try:
   (stage/'points.geojson').write_bytes(payload)
   (stage/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
   shutil.copyfile(ROOT/'coverage/data/kobyaysky_boundary.geojson',stage/'boundary.geojson');stage.rename(dest)
  finally:
   if stage.exists():shutil.rmtree(stage)
 pointer={'snapshot':dest.name,'geojson':dest.name+'/points.geojson','manifest':dest.name+'/manifest.json','boundary':dest.name+'/boundary.geojson'}
 temp=out/'latest.json.tmp';temp.write_text(json.dumps(pointer),encoding='utf-8');os.replace(temp,out/'latest.json')
 export=ROOT/'coverage/data/cells_and_sites_kobyaysky.geojson';export.write_bytes(payload)
 print(json.dumps({'records':len(data['features']),'counts':counts,'file':str(export)},ensure_ascii=True))
if __name__=='__main__':main()
