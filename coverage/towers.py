"""Extract OSM mapped telecom structures in Kobyaysky district; never infer RF range."""
import argparse, hashlib, json, math, os, re, sys, tempfile, shutil, urllib.request
from datetime import datetime, timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/".vendor"))

def classification(tags):
    if tags.get("communication:mobile_phone")=="yes" or tags.get("communication")=="mobile_phone":
        return "cellular_tagged"
    if tags.get("man_made")=="communications_tower" or (tags.get("man_made") in ("mast","tower") and tags.get("tower:type")=="communication"):
        return "telecom_candidate"
    return None

def height_m(value):
    if not value: return None
    m=re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*(?:m)?\s*",value)
    return float(m[1]) if m else None

def feature(kind, ident, lon, lat, tags, timestamp, version, position_kind):
    return {"type":"Feature","id":f"osm/{kind}/{ident}","geometry":{"type":"Point","coordinates":[lon,lat]},"properties":{
        "entity_kind":"mapped_physical_structure","classification":classification(tags),
        "cellular_use_confirmed_by":"osm_tag_only" if classification(tags)=="cellular_tagged" else None,
        "source":"OpenStreetMap","source_url":f"https://www.openstreetmap.org/{kind}/{ident}",
        "osm_type":kind,"osm_id":ident,"osm_version":version,"osm_timestamp":timestamp,
        "position_kind":position_kind,"survey_verified":False,"operator_raw":tags.get("operator"),
        "structure_height_agl_m":height_m(tags.get("height")),"antenna_height_agl_m":None,
        "ground_elevation_m":None,"frequency_mhz":None,"tx_power_dbm":None,
        "antenna_gain_dbi":None,"antenna_azimuth_deg":None,"antenna_downtilt_deg":None,
        "receiver_sensitivity_dbm":None,"range_m":None,"coverage_status":"not_modelled",
        "terrain_model":None,"terrain_profile_ref":None,"range_model":None,
        "tags":tags}}

def extract(path, output, region_id=1399832):
    import osmium
    from shapely import wkb
    from shapely.geometry import Point, mapping
    path=Path(path);output=Path(output);output.mkdir(parents=True,exist_ok=True)
    reader=osmium.io.Reader(str(path))
    source_time=reader.header().get("osmosis_replication_timestamp")
    reader.close()
    factory=osmium.geom.WKBFactory()
    class Handler(osmium.SimpleHandler):
        def __init__(self):
            super().__init__();self.records=[];self.boundary=None
        def node(self,n):
            t=dict(n.tags)
            if classification(t) and n.location.valid():
                self.records.append(feature("node",n.id,n.location.lon,n.location.lat,t,str(n.timestamp),n.version,"mapped_node"))
        def way(self,w):
            t=dict(w.tags)
            if not classification(t): return
            coords=[(n.lon,n.lat) for n in w.nodes if n.location.valid()]
            if coords:
                x=sum(c[0] for c in coords)/len(coords);y=sum(c[1] for c in coords)/len(coords)
                self.records.append(feature("way",w.id,x,y,t,str(w.timestamp),w.version,"mean_of_way_vertices_not_surveyed"))
        def area(self,a):
            if not a.from_way() and a.orig_id()==region_id:
                self.boundary=wkb.loads(factory.create_multipolygon(a),hex=True)
    h=Handler()
    print("Reading PBF and assembling Kobyaysky boundary…",flush=True)
    h.apply_file(str(path),locations=True,idx="flex_mem", filters=[osmium.filter.KeyFilter("communication:mobile_phone", "communication", "tower:type", "man_made", "ISO3166-2", "boundary")])
    if h.boundary is None or h.boundary.is_empty or not h.boundary.is_valid:
        raise ValueError("Complete valid Kobyaysky administrative boundary not found; no layer published")
    records=[f for f in h.records if h.boundary.covers(Point(*f["geometry"]["coordinates"]))]
    mobile=[f for f in records if f['properties']['classification']=='cellular_tagged']
    candidates=[f for f in records if f['properties']['classification']=='telecom_candidate']
    with path.open('rb') as stream: digest=hashlib.file_digest(stream,'sha256').hexdigest()
    snap=digest[:16]+"-"+str(region_id);dest=output/snap
    credit={"source":"https://www.openstreetmap.org","mirror":"https://download.geofabrik.de/russia/far-eastern-fed-district.html","license":"https://opendatacommons.org/licenses/odbl/1-0/","text":"© OpenStreetMap contributors, ODbL 1.0; filtered by tags and district boundary"}
    manifest={"snapshot":"OSM structures: Kobyaysky district","source_sha256":digest,"osm_data_timestamp":source_time,"source_download":"https://download.geofabrik.de/russia/far-eastern-fed-district-latest.osm.pbf","imported_at":datetime.now(timezone.utc).isoformat(),"bbox":list(h.boundary.bounds),"region":"Kobyaysky district","osm_relation_id":region_id,"area_kind":"osm_administrative_boundary","counts":{"cellular_tagged":len(mobile),"telecom_candidates":len(candidates)},"attribution":credit,"warnings":["OSM mapping is incomplete and not a survey","Candidates are not confirmed cellular sites","No RF range has been calculated"]}
    if not dest.exists():
        stage=Path(tempfile.mkdtemp(prefix='.towers-',dir=output))
        for name,features in [('towers.geojson',mobile),('candidates.geojson',candidates)]:
            (stage/name).write_text(json.dumps({"type":"FeatureCollection","attribution":credit,"features":features},ensure_ascii=False),encoding='utf-8')
        (stage/'boundary.geojson').write_text(json.dumps({"type":"Feature","properties":{"osm_relation_id":region_id,"attribution":credit},"geometry":mapping(h.boundary)}),encoding='utf-8')
        (stage/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8');stage.rename(dest)
    pointer={"snapshot":snap,"manifest":f"{snap}/manifest.json","geojson":f"{snap}/towers.geojson","candidates":f"{snap}/candidates.geojson","boundary":f"{snap}/boundary.geojson"}
    tmp=output/'latest.json.tmp';tmp.write_text(json.dumps(pointer),encoding='utf-8');os.replace(tmp,output/'latest.json')
    return manifest

def download():
    url="https://download.geofabrik.de/russia/far-eastern-fed-district-latest.osm.pbf"
    raw=ROOT/'data/coverage/towers/raw';raw.mkdir(parents=True,exist_ok=True)
    dest=raw/'far-east.osm.pbf'
    with urllib.request.urlopen(url+'.md5',timeout=30) as r: expected=r.read().decode().split()[0]
    def checksum(path):
        with path.open('rb') as f: return hashlib.file_digest(f,'md5').hexdigest()
    if not dest.exists() or checksum(dest)!=expected:
        temp=dest.with_suffix('.part')
        try:
            with urllib.request.urlopen(url,timeout=120) as r,temp.open('wb') as f: shutil.copyfileobj(r,f)
            if checksum(temp)!=expected: raise ValueError('Geofabrik MD5 mismatch; prior file retained')
            os.replace(temp,dest)
        finally:
            if temp.exists(): temp.unlink()
    return dest

def main():
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group(required=True);g.add_argument('--input',type=Path);g.add_argument('--download',action='store_true')
    p.add_argument('--output',type=Path,default=ROOT/'data/coverage/towers');a=p.parse_args()
    print(json.dumps(extract(download() if a.download else a.input,a.output),ensure_ascii=True,indent=2))
if __name__=='__main__':main()
