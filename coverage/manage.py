"""Local OpenCellID snapshots. Python standard library only."""
import argparse, csv, gzip, hashlib, json, math, os, shutil, tempfile
import urllib.request, urllib.parse
from datetime import datetime, timezone
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "coverage"
REPO = "https://huggingface.co"
DATASET = "yuiseki/opencellid"
FIELDS = "radio,mcc,net,area,cell,unit,lon,lat,range,samples,changeable,created,updated,averageSignal".split(",")
CREDIT = {"source":"https://opencellid.org", "mirror": "https://huggingface.co/datasets/yuiseki/opencellid", "license":"https://creativecommons.org/licenses/by-sa/4.0/", "text":"Cell data from OpenCellID, CC BY-SA 4.0; filtered by MCC and bounding box."}

def sha256(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def get_json(url):
    with urllib.request.urlopen(url, timeout=60) as r:
        return json.load(r)

def latest():
    meta = get_json(f"{REPO}/api/datasets/{DATASET}")
    revision = meta["sha"]
    files = get_json(f"{REPO}/api/datasets/{DATASET}/tree/{revision}?recursive=true&limit=1000")
    candidates = [f for f in files if f["path"].startswith("raw/") and f["path"].endswith("/cell_towers.csv.gz")]
    if not candidates:
        raise ValueError("No raw CSV snapshot in public mirror")
    f = max(candidates, key=lambda x:x["path"])
    return revision, f

def import_csv(path, output, bbox, provenance, in_scope=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    digest = sha256(path)
    snapshot = output / digest[:16]
    if snapshot.exists():
        manifest = json.loads((snapshot / "manifest.json").read_text(encoding="utf-8"))
        if manifest["bbox"] != list(bbox):
            snapshot = output / (digest[:16] + "-" + hashlib.sha256(str(bbox).encode()).hexdigest()[:8])
    stage = Path(tempfile.mkdtemp(prefix=".import-", dir=output))
    counts = {"rows":0,"invalid":0,"outside":0,"cells":0}
    seen = set()
    try:
        opener = gzip.open if str(path).endswith(".gz") else open
        with opener(path, "rt", encoding="utf-8-sig", newline="") as stream, (stage/"cells.geojson").open("w",encoding="utf-8") as out:
            reader = csv.reader(stream)
            first = next(reader)
            if first == FIELDS:
                rows = reader
            elif first[0] in ("GSM","UMTS","LTE","NR","CDMA","NBIOT"):
                import itertools
                rows = itertools.chain([first],reader)
            else:
                raise ValueError("Unrecognized OpenCellID CSV header")
            out.write('{"type":"FeatureCollection","features":[')
            for row in rows:
                counts["rows"] += 1
                try:
                    r = dict(zip(FIELDS,row))
                    if len(row) != len(FIELDS): raise ValueError()
                    lon, lat = float(r["lon"]), float(r["lat"])
                    if not math.isfinite(lon+lat) or not -180<=lon<=180 or not -90<=lat<=90: raise ValueError()
                    if int(r["mcc"]) != 250 or not (bbox[0]<=lon<=bbox[2] and bbox[1]<=lat<=bbox[3]):
                        counts["outside"] += 1
                        continue
                    if in_scope is not None and not in_scope(lon,lat):
                        counts["outside"] += 1
                        continue
                    props = {k:int(r[k]) for k in ("mcc","net","area","cell","range","samples","created","updated")}
                    if props["range"]<0 or props["samples"]<0: raise ValueError()
                    props.update(radio=r["radio"], coverage_status="unknown", source="OpenCellID", position_kind="estimated_cell", range_kind="reported_estimate_not_coverage", snapshot=provenance.get("snapshot","local"))
                    key = (r["radio"],r["mcc"],r["net"],r["area"],r["cell"])
                    if key in seen: continue
                    seen.add(key)
                    if counts["cells"]: out.write(",")
                    json.dump({"type":"Feature","geometry":{"type":"Point","coordinates":[lon,lat]},"properties":props},out)
                    counts["cells"] += 1
                except (KeyError,ValueError,OverflowError):
                    counts["invalid"] += 1
            out.write("]}")
        if not counts["cells"]: raise ValueError("No matching cells; previous snapshot retained")
        if counts["invalid"]: raise ValueError(f"Invalid rows: {counts['invalid']}; previous snapshot retained")
        manifest = dict(provenance, sha256=digest, bbox=list(bbox), area_kind="bounding_box_not_administrative_boundary", counts=counts, imported_at=datetime.now(timezone.utc).isoformat(), attribution=provenance.get("attribution", CREDIT), warnings=["Not an RF coverage map", "No data does not mean no service", "Not validated at flight altitude", "A snapshot does not establish historical service availability"])
        (stage/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
        if not snapshot.exists(): stage.rename(snapshot)
        else: shutil.rmtree(stage)
        temp = output/"latest.json.tmp"
        temp.write_text(json.dumps({"snapshot":snapshot.name,"manifest":f"{snapshot.name}/manifest.json","geojson":f"{snapshot.name}/cells.geojson"}),encoding="utf-8")
        os.replace(temp,output/"latest.json")
        return manifest
    finally:
        if stage.exists(): shutil.rmtree(stage)

def update(output, bbox, in_scope=None):
    revision,f = latest()
    raw = DATA / "raw"
    raw.mkdir(parents=True,exist_ok=True)
    dest = raw / (f["path"].split("/")[1]+"-cell_towers.csv.gz")
    expected = f.get("lfs",{}).get("oid")
    valid = dest.exists() and expected and sha256(dest)==expected
    if not valid:
        temp = dest.with_suffix(".part")
        try:
            with urllib.request.urlopen(f"{REPO}/datasets/{DATASET}/resolve/{revision}/{f['path']}",timeout=120) as response, temp.open("wb") as out:
                shutil.copyfileobj(response,out)
            actual = sha256(temp)
            if expected and actual!=expected: raise ValueError("Mirror checksum mismatch")
            os.replace(temp,dest)
        finally:
            if temp.exists(): temp.unlink()
    return import_csv(dest, output, bbox, {"snapshot":f["path"].split("/")[1],"revision":revision,"source_file":f["path"],"source_url":f"{REPO}/datasets/{DATASET}/resolve/{revision}/{f['path']}"}, in_scope=in_scope)

def historical(output, bbox, in_scope=None):
    """Fetch bounded historical OpenCellID data from the public read-only playground."""
    w,s,e,n=bbox
    query = ("SELECT radio,mcc,net,area,cell,unit,lon,lat,range,samples,changeable,"
             "toUnixTimestamp(created) AS created,toUnixTimestamp(updated) AS updated,averageSignal "
             f"FROM cell_towers WHERE mcc=250 AND lon BETWEEN {w} AND {e} "
             f"AND lat BETWEEN {s} AND {n} ORDER BY radio,net,area,cell FORMAT CSVWithNames")
    url="https://play.clickhouse.com/?"+urllib.parse.urlencode({"user":"play","query":query})
    raw=Path(output)/"historical"/"raw"
    raw.mkdir(parents=True,exist_ok=True)
    dest=raw/"clickhouse.csv"
    temp=dest.with_suffix(".part")
    try:
        with urllib.request.urlopen(url,timeout=90) as r, temp.open("wb") as f:
            shutil.copyfileobj(r,f)
        # Publication validates the CSV before replacing either the pointer or cached input.
        credit=dict(CREDIT,mirror="https://clickhouse.com/docs/get-started/sample-datasets/cell-towers")
        manifest=import_csv(temp,Path(output)/"historical",bbox,{
            "snapshot":"historical OpenCellID via ClickHouse (observations through 2020)",
            "source_url":url,"query":query,"historical":True,"attribution":credit}, in_scope=in_scope)
        os.replace(temp,dest)
        return manifest
    finally:
        if temp.exists(): temp.unlink()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=["update","import","historical"])
    p.add_argument("--input",type=Path)
    p.add_argument("--output",type=Path,default=DATA)
    p.add_argument("--bbox",nargs=4,type=float,default=[105,55,163,77],metavar=("WEST","SOUTH","EAST","NORTH"))
    a=p.parse_args()
    from coverage.scope import load
    district=load()
    from shapely.geometry import Point
    in_scope=lambda lon,lat: district.covers(Point(lon,lat))
    if a.bbox==[105,55,163,77]: a.bbox=list(district.bounds)
    w,s,e,n=a.bbox
    if not (-180<=w<e<=180 and -90<=s<n<=90): p.error("Invalid bbox")
    if a.command=="import" and not a.input: p.error("import requires --input")
    try:
        result = historical(a.output,a.bbox,in_scope=in_scope) if a.command=="historical" else update(a.output,a.bbox,in_scope=in_scope) if a.command=="update" else import_csv(a.input,a.output,a.bbox,{"snapshot":"local-import"},in_scope=in_scope)
        from coverage.scope import clip_local
        scoped_output=a.output/"historical" if a.command=="historical" else a.output
        result=clip_local(scoped_output)
        print(json.dumps(result,ensure_ascii=True,indent=2))
    except Exception as exc:
        p.exit(1,f"Update failed ({type(exc).__name__}): {exc}\n")
if __name__=="__main__": main()
