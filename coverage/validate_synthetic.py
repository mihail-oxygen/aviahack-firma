"""Validate complete generated input, not just a small sample."""
import collections
import json
import math
from .model_input import SyntheticCoverage
import shapely
from shapely.geometry import shape, Point


def validate():
    if not __debug__:
        raise RuntimeError('Run validation without -O: assertions must remain enabled')
    ds = SyntheticCoverage(verify_all=True)
    ids = set()
    shapely.prepare(ds.boundary)
    boundary_tolerance_deg = 1e-10  # ~0.01 mm, only floating-point shared-edge noise
    boundary_with_slack = ds.boundary.buffer(boundary_tolerance_deg)
    shapely.prepare(boundary_with_slack)
    max_outside_area_deg2 = 0.
    sites = {s['station_id'] for s in ds.radio.stations}
    counts = [collections.Counter() for _ in ds.cfg['grid']['heights_agl_m']]
    areas = [collections.Counter() for _ in counts]
    examples = {}
    for feature in ds.iter_cells():
        p = feature['properties']
        if p['cell_id'] in ids:
            raise ValueError('Duplicate cell ID')
        ids.add(p['cell_id'])
        assert p['data_kind'] == 'synthetic'
        geom = shape(feature['geometry'])
        assert geom.is_valid and not geom.is_empty
        if not ds.boundary.covers(geom):
            # Coincident floating-point boundaries can make covers=False even
            # when the set difference is empty; check the actual outside part.
            outside = geom.difference(ds.boundary)
            max_outside_area_deg2 = max(max_outside_area_deg2, outside.area)
            assert outside.area < 1e-14 and boundary_with_slack.covers(geom), (p['cell_id'], outside.area)
        assert geom.covers(Point(p['sample_lon'], p['sample_lat']))
        assert len(p['layers']) == len(counts)
        assert p['area_m2'] > 0
        for i, row in enumerate(p['layers']):
            assert row['height_agl_m'] == ds.cfg['grid']['heights_agl_m'][i]
            status = row['link_status']
            assert 0 <= row['signal_quality'] <= 1
            assert 0 <= row['packet_loss_probability'] <= 1
            for value in row.values():
                if isinstance(value, float):
                    assert math.isfinite(value)
            if status == 'unavailable':
                assert row['serving_station_id'] is None
                assert row['packet_loss_probability'] == 1
                assert row['uplink_delay_s'] is None and row['downlink_delay_s'] is None
                assert row['signal_quality'] == 0
                assert not row['reachable_station_ids']
            else:
                assert row['serving_station_id'] in sites
                assert row['serving_station_id'] in row['reachable_station_ids']
                assert row['uplink_margin_db'] >= -.0001 and row['downlink_margin_db'] >= -.0001
                assert row['signal_quality'] > 0
            assert all(site in sites for site in row['reachable_station_ids'])
            counts[i][status] += 1
            areas[i][status] += p['area_m2']
            if status not in examples:
                queried = ds.link_at(p['sample_lon'], p['sample_lat'], row['height_agl_m'])
                assert queried['link_status'] == status
                assert queried['serving_station_id'] == row['serving_station_id']
                if row['link_margin_db'] is not None:
                    assert math.isclose(queried['link_margin_db'], row['link_margin_db'], abs_tol=.001)
                examples[status] = {'cell_id': p['cell_id'], 'lon': p['sample_lon'], 'lat': p['sample_lat'],
                                    'height_agl_m': row['height_agl_m'], 'result': queried}
    assert len(ids) == ds.manifest['cell_count']
    assert [dict(c) for c in counts] == ds.manifest['counts_by_height']
    assert set(examples) == {'available', 'degraded', 'unavailable'}
    for area in areas:
        assert math.isclose(sum(area.values()), ds.district.area, rel_tol=1e-9)
    for fn in (lambda: ds.link_at(129.7, 62, 100), lambda: ds.link_at(130, 65.5, 123)):
        try:
            fn()
        except ValueError:
            pass
        else:
            raise AssertionError('Expected query rejection')
    output = {'verified_cells': len(ids), 'verified_layer_records': len(ids) * len(counts),
              'all_manifest_hashes_valid': True, 'partition_area_matches_district': True,
              'model_reader_roundtrip_valid': True, 'every_cell_geometry_valid_and_in_district': True,
              'boundary_tolerance_deg': boundary_tolerance_deg, 'max_outside_area_deg2': max_outside_area_deg2, 'outside_and_unsupported_height_rejected': True,
              'examples': examples}
    (ds.directory / 'validation.json').write_text(json.dumps(output,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in output.items() if k != 'examples'},indent=2))
    return output


if __name__ == '__main__':
    validate()
