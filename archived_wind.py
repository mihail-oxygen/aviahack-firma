"""ERA5 wind direction with a prescribed smooth 0–10 m/s speed scenario."""
import json
import math
from pathlib import Path
import numpy as np
from pyproj import CRS, Transformer


DEFAULT_SCENARIO = Path(__file__).parent / 'data/processed/route_wind_scenario.json'


class ArchivedWind:
    def __init__(self, path=DEFAULT_SCENARIO, *, truth=False):
        data = json.loads(Path(path).read_text(encoding='utf-8'))
        if len(data['rows']) != 25 or any(len(row['values']) != 2 for row in data['rows']):
            raise ValueError('Expected complete 5x5, two-hour ERA5 scenario')
        self.truth = truth
        self.source = data['source']
        self.times = data['times']
        self.lats = sorted({row['latitude'] for row in data['rows']})
        self.lons = sorted({row['longitude'] for row in data['rows']})
        self.field = np.zeros((2, 5, 5, 2))
        for row in data['rows']:
            i, j = self.lats.index(row['latitude']), self.lons.index(row['longitude'])
            for hour, value in enumerate(row['values']):
                speed = value['wind_speed_100m']
                direction = math.radians(value['wind_direction_100m'])
                self.field[hour, i, j] = (-speed*math.sin(direction), -speed*math.cos(direction))
        if not np.isfinite(self.field).all():
            raise ValueError('Missing wind values')
        local = CRS.from_proj4('+proj=aeqd +lat_0=65.50013888888888 +lon_0=130.49972222222223 +datum=WGS84 +units=m +no_defs')
        self.to_geo = Transformer.from_crs(local, 'EPSG:4326', always_xy=True)

    def __call__(self, x_m, y_m, z_m, t_s):
        lon, lat = self.to_geo.transform(x_m, y_m)
        i = min(3, max(0, int(np.searchsorted(self.lats, lat)-1)))
        j = min(3, max(0, int(np.searchsorted(self.lons, lon)-1)))
        fy = float(np.clip((lat-self.lats[i])/(self.lats[i+1]-self.lats[i]), 0, 1))
        fx = float(np.clip((lon-self.lons[j])/(self.lons[j+1]-self.lons[j]), 0, 1))
        def sample(hour):
            a = self.field[hour]
            return ((1-fy)*((1-fx)*a[i,j]+fx*a[i,j+1])+
                    fy*((1-fx)*a[i+1,j]+fx*a[i+1,j+1]))
        first = sample(0)
        alpha = float(np.clip(t_s/3600, 0, 1)) if self.truth else 0.
        vector = (1-alpha)*first + alpha*sample(1) if self.truth else first
        if self.truth:
            # The replay keeps ERA5's evolving direction. A deterministic,
            # continuous speed profile makes wind correction visible; it is a
            # scenario, not sub-hourly ERA5 measurements or random gusts.
            speed = 5. + 5.*math.sin(2*math.pi*t_s/240.)
            magnitude = np.linalg.norm(vector)
            vector = vector*(speed/magnitude) if magnitude > 1e-9 else vector
        return np.r_[vector, 0.]
