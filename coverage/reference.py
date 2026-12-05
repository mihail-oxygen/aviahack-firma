"""Restore the original broad input layer plus district sites, for reference only."""
import hashlib,json,os,shutil,tempfile
from pathlib import Path
from coverage.scope import load
from coverage.merge import combine,ROOT

def main():
 from shapely.geometry import box,Point
 base=ROOT/'data/coverage'
 archive=json.loads((ROOT/'coverage/archive/historical_source_snapshot.json').read_text(encoding='utf-8'))
 old=base/'historical'/archive['sha256'][:16]
 if not (old/'cells.geojson').exists():
  from coverage.manage import import_csv
  cached=base/'historical/raw/clickhouse.csv'
  if not cached.exists():raise FileNotFoundError('Original CSV missing: restore the original 7854-row source before building reference')
  archive_cache=base/'reference-source'
  imported=import_csv(cached,archive_cache,archive['bbox'],archive)
  old=archive_cache/imported['sha256'][:16]
 g=json.loads((old/'cells.geojson').read_text(encoding='utf-8'))
 if len(g['features'])!=7854:raise ValueError('Original input must have 7854 cells; no reference published')
 sources=[('historical_cells','cell_estimate',g,archive)]
 p=base/'towers';latest=json.loads((p/'latest.json').read_text());m=json.loads((p/latest['manifest']).read_text(encoding='utf-8'))
 for key,kind in [('geojson','mapped_cellular_structure'),('candidates','telecom_candidate')]:
  sources.append((key,kind,json.loads((p/latest[key]).read_text(encoding='utf-8')),m))
 data,counts=combine(sources,box(*archive['bbox']));data['scope']='original broad source extent: reference only'
 district=load()
 for f in data['features']:f['properties']['within_project_district']=district.covers(Point(*f['geometry']['coordinates']))
 payload=json.dumps(data,ensure_ascii=False).encode();digest=hashlib.sha256(payload).hexdigest();out=base/'reference';out.mkdir(exist_ok=True);dest=out/digest[:16]
 manifest={'snapshot':'Original 7854 cells + mapped district structures','area_kind':'reference_extent','bbox':archive['bbox'],'region':'Reference extent; project remains Kobyaysky district','counts':counts,'sha256':digest,'description':'Полный исходный слой: 7854 соты + сооружения района. Точки вне границы — справочная подложка; расчётная территория остаётся Кобяйским районом.','attribution':{'text':'OpenCellID: CC BY-SA 4.0; © OpenStreetMap contributors: ODbL 1.0; provenance per record','source':'https://opencellid.org ; https://www.openstreetmap.org','license':'CC BY-SA 4.0 / ODbL 1.0','mirror':'ClickHouse / Geofabrik'}}
 if not dest.exists():
  stage=Path(tempfile.mkdtemp(prefix='.reference-',dir=out))
  try:
   (stage/'points.geojson').write_bytes(payload);(stage/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
   shutil.copyfile(ROOT/'coverage/data/kobyaysky_boundary.geojson',stage/'boundary.geojson');stage.rename(dest)
  finally:
   if stage.exists():shutil.rmtree(stage)
 pointer={'snapshot':dest.name,'geojson':dest.name+'/points.geojson','manifest':dest.name+'/manifest.json','boundary':dest.name+'/boundary.geojson'}
 temp=out/'latest.json.tmp';temp.write_text(json.dumps(pointer),encoding='utf-8');os.replace(temp,out/'latest.json')
 target=ROOT/'data/processed/communication_points_reference.geojson';target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(payload)
 print(json.dumps({'total':len(data['features']),'inside_district':sum(f['properties']['within_project_district'] for f in data['features']),'counts':counts,'file':str(target)}))
if __name__=='__main__':main()
