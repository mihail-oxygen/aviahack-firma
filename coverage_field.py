"""Smooth local interpolation of synthetic point coverage, not measured radio coverage."""
from collections import defaultdict
import json,math
from pathlib import Path
import numpy as np
from pyproj import Transformer

DEFAULT_SOURCE=Path(__file__).parent/'data/terrain/visualizations/coverage_overlay/coverage_on_terrain.geojson'
LOCAL_CRS='+proj=aeqd +lat_0=65.50013888888888 +lon_0=130.49972222222223 +datum=WGS84 +units=m +no_defs'

class PointCoverage:
    def __init__(self,path=DEFAULT_SOURCE,radius_m=1500.,zero_threshold=.001):
        if not math.isfinite(radius_m) or radius_m<=0:raise ValueError('Positive interpolation radius required')
        if not 0<=zero_threshold<1:raise ValueError('Invalid signal threshold')
        self.radius=radius_m;self.zero_threshold=zero_threshold;self.buckets=defaultdict(list)
        self.path=Path(path);self.samples=[]
        data=json.loads(self.path.read_text(encoding='utf-8-sig'))
        projection=Transformer.from_crs(4326,LOCAL_CRS,always_xy=True)
        for f in data['features']:
            p=f.get('properties') or {}
            if p.get('data_kind')!='synthetic' or p.get('overlay_status')=='reference':continue
            if p.get('height_agl_m')!=100.:raise ValueError('Expected exported 100 m AGL layer')
            if f['geometry']['type']!='Point':raise ValueError('Expected Point geometry')
            x,y=projection.transform(*f['geometry']['coordinates'][:2])
            q=float(p['signal_quality'])
            if not np.isfinite([x,y,q]).all() or not 0<=q<=1:raise ValueError('Invalid coverage sample')
            self.samples.append((x,y,q))
            self.buckets[self._key(x,y)].append((x,y,q))
        if not self.samples:raise ValueError('No synthetic coverage points')
        self.samples=np.array(self.samples)
    def _key(self,x,y):return math.floor(x/self.radius),math.floor(y/self.radius)
    def quality(self,x,y):
        if not np.isfinite([x,y]).all():raise ValueError('Finite coordinates required')
        ix,iy=self._key(x,y)
        candidates=[p for dx in (-1,0,1) for dy in (-1,0,1)
                    for p in self.buckets.get((ix+dx,iy+dy),())]
        if not candidates:return None
        values=np.asarray(candidates);d2=np.sum((values[:,:2]-(x,y))**2,axis=1)
        use=d2<self.radius*self.radius
        if not np.any(use):return None
        d2=d2[use];q=values[use,2]
        if d2.min()<1e-8:value=float(q[d2.argmin()])
        else:
            # Compact smooth kernel; inverse-distance term preserves original nodes.
            r=np.sqrt(d2)/self.radius
            weights=(1-r)**4*(1+4*r)/d2
            value=float(np.dot(weights,q)/weights.sum())
        # Explicit simulator link threshold creates a zero-signal interior.
        return float(np.clip((value-self.zero_threshold)/(1-self.zero_threshold),0.,1.))
    def __call__(self,x,y):
        value=self.quality(x,y)
        # Conservative simulation policy only: unknown does not assert measured absence.
        return 0. if value is None else value
