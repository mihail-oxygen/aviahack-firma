"""Overlay existing synthetic coverage samples/reference points on the existing DEM scene.

This is visual registration, not a radio calculation using the real DEM.
"""
from __future__ import annotations
import argparse
from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_COVERAGE = ROOT/'data/synthetic/connectivity/synthetic_coverage.jsonl.gz'
DEFAULT_REFERENCE = ROOT/'data/synthetic/connectivity/reference_points_kobyaysky.geojson'
DEFAULT_BOUNDARY = ROOT/'coverage/data/kobyaysky_boundary.geojson'
DEFAULT_DEM = ROOT/'data/terrain/raw/Copernicus_DSM_COG_10_N65_00_E130_00_DEM.tif'
DEFAULT_OUTPUT = ROOT/'data/terrain/visualizations/coverage_overlay'
COLORS = {'available':'#159b65','degraded':'#e9a323','unavailable':'#d94c58','reference':'#4169d1'}


def features(path):
    path=Path(path)
    if path.name.endswith(('.jsonl.gz','.jsonl')):
        opener=gzip.open if path.suffix=='.gz' else open
        with opener(path,'rt',encoding='utf-8-sig') as f:
            for i,line in enumerate(f,1):
                if line.strip():
                    obj=json.loads(line)
                    if obj.get('type')!='Feature': raise ValueError(f'{path}:{i}: expected GeoJSON Feature')
                    yield obj
    else:
        obj=json.loads(path.read_text(encoding='utf-8-sig'))
        if obj.get('type')!='FeatureCollection': raise ValueError('Expected GeoJSON FeatureCollection')
        yield from obj['features']


def decode_feature(feature, height_agl_m, *, reference=False):
    p=feature.get('properties') or {}; geometry=feature.get('geometry') or {}
    if 'sample_lon' in p and 'sample_lat' in p:
        lon,lat=p['sample_lon'],p['sample_lat']
    elif geometry.get('type')=='Point':
        lon,lat=geometry['coordinates'][:2]
    else:
        raise ValueError('Expected sample_lon/sample_lat or Point coordinates; polygons are not coverage samples')
    lon,lat=float(lon),float(lat)
    if not all(math.isfinite(x) for x in (lon,lat)) or not (-180<=lon<=180 and -90<=lat<=90):
        raise ValueError('Invalid lon/lat')
    layer=None
    if not reference and p.get('layers') is not None:
        matching=[v for v in p['layers'] if v['height_agl_m']==height_agl_m]
        if len(matching)!=1: raise ValueError(f'AGL {height_agl_m:g} m must have exactly one exported layer')
        layer=matching[0]
    elif not reference and p.get('data_kind')=='synthetic' and 'link_status' in p:
        if p.get('height_agl_m')!=height_agl_m: raise ValueError('Point AGL does not match the requested layer')
        layer=p
    if layer is not None:
        if p.get('data_kind')!='synthetic': raise ValueError('Expected explicitly synthetic coverage data')
        status=layer['link_status']
        if status not in COLORS or status=='reference': raise ValueError('Unknown coverage status')
        q=float(layer['signal_quality'])
        if not math.isfinite(q) or not 0<=q<=1: raise ValueError('Invalid signal quality')
    else:
        status='reference'  # Never turn an unknown cell/tower position into measured coverage.
    props=dict(p)
    if layer is not None:
        props.pop('layers',None);props.update(layer)
    props.update(overlay_status=status,source_feature_id=feature.get('id',p.get('cell_id')))
    return lon,lat,props


def source_name(path):
    try: return Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError: return str(Path(path).resolve())


def file_hash(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()


def prepare_overlay(dem_path=DEFAULT_DEM, coverage_path=DEFAULT_COVERAGE,
                    reference_path=DEFAULT_REFERENCE, boundary_path=DEFAULT_BOUNDARY,
                    height_agl_m=100., display_offset_m=35.):
    import numpy as np
    import rasterio
    from pyproj import CRS,Transformer
    from shapely.geometry import shape,Point
    from shapely.ops import unary_union
    if not math.isfinite(height_agl_m) or height_agl_m<=0: raise ValueError('AGL must be positive and finite')
    if not math.isfinite(display_offset_m) or display_offset_m<=0: raise ValueError('Display offset must be positive and finite')
    district_doc=json.loads(Path(boundary_path).read_text(encoding='utf-8-sig'))
    district=unary_union([shape(f['geometry']) for f in district_doc['features']]) if district_doc.get('type')=='FeatureCollection' else shape(district_doc.get('geometry',district_doc))
    if district.is_empty or not district.is_valid: raise ValueError('Invalid district geometry')
    report={'schema_version':1,'height_agl_m':height_agl_m,'display_offset_m':display_offset_m,
            'rendering':'real DEM elevation plus display offset; synthetic statuses unchanged',
            'coverage_recomputed':False,'counts':{},'sources':{},
            'display_z_reference':'DEM elevation; vertical datum unverified; display only',
            'limitations':['Synthetic coverage was computed on artificial terrain, not this DEM.',
                           'Reference points have unknown coverage. Absence of samples is unknown, not unavailable.',
                           'AGL selects an existing dataset layer; display offset is not aircraft altitude.']}
    result=[]
    with rasterio.open(dem_path) as ds:
        if ds.crs is None: raise ValueError('DEM requires CRS')
        if ds.units[0] and ds.units[0].lower() not in ('m','meter','metre','meters','metres'):
            raise ValueError('DEM elevation must be metres')
        source_crs=CRS.from_user_input(ds.crs)
        center_x,center_y=ds.transform*(ds.width/2,ds.height/2)
        source_to_geo=Transformer.from_crs(source_crs,4326,always_xy=True)
        lon0,lat0=source_to_geo.transform(center_x,center_y)
        local_crs=CRS.from_proj4(f'+proj=aeqd +lat_0={lat0} +lon_0={lon0} +datum=WGS84 +units=m +no_defs')
        geo_to_source=Transformer.from_crs(4326,source_crs,always_xy=True)
        geo_to_local=Transformer.from_crs(4326,local_crs,always_xy=True)
        report['local_crs']=local_crs.to_string()
        report['dem_bounds']=dict(zip(('left','bottom','right','top'),ds.bounds))
        for label,path,is_reference in [('coverage',coverage_path,False),('reference',reference_path,True)]:
            if path is None: continue
            count=Counter(total=0,outside_dem=0,outside_district=0,nodata=0,displayed=0)
            for feature in features(path):
                count['total']+=1
                lon,lat,p=decode_feature(feature,height_agl_m,reference=is_reference)
                x,y=geo_to_source.transform(lon,lat)
                if not all(math.isfinite(v) for v in (x,y)): raise ValueError('Invalid projected coordinates')
                row,col=ds.index(x,y)
                if not (0<=row<ds.height and 0<=col<ds.width):
                    count['outside_dem']+=1;continue
                if not district.covers(Point(lon,lat)):
                    count['outside_district']+=1;continue
                ground=next(ds.sample([(x,y)],masked=True))[0]
                if np.ma.is_masked(ground) or not np.isfinite(ground):
                    count['nodata']+=1;continue
                east,north=geo_to_local.transform(lon,lat);z=float(ground)+display_offset_m
                p.update(dem_elevation_m=float(ground),display_offset_m=display_offset_m,
                         display_z_m=z,display_x_m=float(east),display_y_m=float(north),overlay_source_layer=label)
                result.append({'type':'Feature','geometry':{'type':'Point','coordinates':[lon,lat]},'properties':p})
                count['displayed']+=1
            report['counts'][label]=dict(count)
            report['sources'][label]={'file':source_name(path),'sha256':file_hash(path)}
    for key,path in [('dem',dem_path),('district_boundary',boundary_path)]:
        report['sources'][key]={'file':source_name(path),'sha256':file_hash(path)}
    report['status_counts']=dict(Counter(f['properties']['overlay_status'] for f in result))
    return {'type':'FeatureCollection','name':'coverage_samples_on_real_dem',
            'data_kind':'visual_overlay_not_radio_recalculation','features':result},report


def create_plotter(dem_path, overlay, report, *, off_screen=False, vertical_exaggeration=1.):
    import numpy as np
    import pyvista as pv
    # Use precisely the existing terrain builder; discard its old circle demo and UI.
    try:
        from .visualize_terrain import create_interactive_plotter,IVORY,BACKGROUND,INK,ORANGE
    except ImportError:
        from visualize_terrain import create_interactive_plotter,IVORY,BACKGROUND,INK,ORANGE
    if not math.isfinite(vertical_exaggeration) or vertical_exaggeration<=0: raise ValueError('Invalid Z scale')
    base=create_interactive_plotter(Path(dem_path),off_screen=True)
    try:
        terrain=base.actors['terrain'].mapper.dataset.copy(deep=True)
        route=base.actors['flight_trajectory'].mapper.dataset.copy(deep=True)
    finally: base.close()
    plotter=pv.Plotter(off_screen=off_screen,window_size=(1500,1000))
    plotter.set_background(BACKGROUND)
    plotter.add_mesh(terrain,color=IVORY,ambient=.35,diffuse=.6,specular=.08,name='terrain')
    route_actor=plotter.add_mesh(route,color=ORANGE,line_width=3,name='demo_route',label='Demo route')
    actors=[]
    for status,color in COLORS.items():
        records=[f for f in overlay['features'] if f['properties']['overlay_status']==status]
        if not records: continue
        xyz=np.array([[f['properties'][key] for key in ('display_x_m','display_y_m','display_z_m')] for f in records])
        actor=plotter.add_mesh(pv.PolyData(xyz),color=color,point_size=5 if status!='reference' else 12,
                              render_points_as_spheres=True,lighting=False,opacity=.8,name='coverage_'+status,
                              label=f'{status}: {len(records)}')
        actors.append(actor)
    plotter.add_text('GREEN available: '+str(report['status_counts'].get('available',0))+'\n'
       'YELLOW degraded: '+str(report['status_counts'].get('degraded',0))+'\n'
       'RED unavailable: '+str(report['status_counts'].get('unavailable',0))+'\n'
       'BLUE reference: '+str(report['status_counts'].get('reference',0))+'\n'
       'ORANGE demo route',position='upper_right',font_size=12,color=INK)
    plotter.add_text('REAL DEM + SYNTHETIC COVERAGE\n'
       f'AGL layer: {report["height_agl_m"]:g} m; points: {len(overlay["features"])}; Z display x{vertical_exaggeration:g}\n'
       f'Reference in tile: {report["counts"].get("reference",{}).get("displayed",0)}\n'
       'Visual overlay only; NOT recomputed on real terrain',
       position='upper_left',font_size=12,color=INK)
    plotter.add_text('Mouse rotate/zoom/pan | R reset | V coverage | T demo route\n'
                     'No points = unknown; red points = synthetic unavailable',
                     position='lower_left',font_size=12,color=INK)
    state={'points':True,'route':True}
    def toggle_points():
        state['points']=not state['points']
        for actor in actors:actor.SetVisibility(state['points'])
        plotter.render()
    def toggle_route():
        state['route']=not state['route'];route_actor.SetVisibility(state['route']);plotter.render()
    plotter.set_scale(zscale=vertical_exaggeration)
    plotter.enable_parallel_projection()
    bounds=plotter.bounds;cx,cy,cz=plotter.center
    span=max(bounds[1]-bounds[0],bounds[3]-bounds[2])
    plotter.camera_position=[(cx+span*.85,cy-span*.85,bounds[5]+span*.85),(cx,cy,cz),(0,0,1)]
    plotter.reset_camera();plotter.camera.zoom(1.05)
    camera=tuple(tuple(v for v in part) for part in plotter.camera_position)
    def reset():plotter.camera_position=camera;plotter.render()
    plotter.add_key_event('v',toggle_points);plotter.add_key_event('t',toggle_route);plotter.add_key_event('r',reset)
    return plotter


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dem',type=Path,default=DEFAULT_DEM)
    parser.add_argument('--coverage',type=Path,default=DEFAULT_COVERAGE)
    parser.add_argument('--reference',type=Path,default=DEFAULT_REFERENCE)
    parser.add_argument('--boundary',type=Path,default=DEFAULT_BOUNDARY)
    parser.add_argument('--height-agl',type=float,default=100.)
    parser.add_argument('--display-offset',type=float,default=35.)
    parser.add_argument('--vertical-exaggeration',type=float,default=1.)
    parser.add_argument('--output-dir',type=Path,default=DEFAULT_OUTPUT)
    parser.add_argument('--screenshot',action='store_true',help='Render PNG off-screen and exit')
    parser.add_argument('--export-only',action='store_true',help='Export filtered GeoJSON/report without VTK')
    args=parser.parse_args()
    overlay,report=prepare_overlay(args.dem,args.coverage,args.reference,args.boundary,args.height_agl,args.display_offset)
    args.output_dir.mkdir(parents=True,exist_ok=True)
    for name,obj in [('coverage_on_terrain.geojson',overlay),('overlay_report.json',report)]:
        (args.output_dir/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2))
    if args.export_only:return
    plotter=create_plotter(args.dem,overlay,report,off_screen=args.screenshot,vertical_exaggeration=args.vertical_exaggeration)
    try:
        if args.screenshot:
            plotter.show(screenshot=str(args.output_dir/'terrain_coverage.png'),auto_close=False)
        else:plotter.show(title='Coverage on real Kobyaysky terrain',auto_close=False)
    finally:plotter.close()


if __name__=='__main__':main()