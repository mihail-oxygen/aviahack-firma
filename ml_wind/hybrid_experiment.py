"""Predeclared validation selection of control/navigation pairs; frozen test check."""
import argparse
import csv
import itertools
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from ml_wind.forecast import ARTIFACTS
from ml_wind.long_horizon_experiment import atomic_json
from ml_wind.long_train import load_split, sha256
from ml_wind.review_experiment import timestamps
from ml_wind.review_flights import run_flight

OUTPUT = Path(__file__).with_name('hybrid_artifacts')
CONFIGS = {'autopilot': ('autopilot', None), 'persistence': ('persistence', None),
           'ema': ('ema', None), 'kalman': ('kalman', None), 'ridge': ('ridge', None),
           'catboost': ('catboost', None), 'ridge+ema': ('ridge', 'ema'),
           'ema+ridge': ('ema', 'ridge')}
METRICS = ('mae_m', 'rmse_m', 'max_deviation_m', 'final_deviation_m', 'outage_mae_m',
           'nav_mae_m', 'nav_rmse_m', 'nav_max_m', 'nav_final_m', 'compute_s', 'cpu_s',
           'prediction_compute_s')


def episodes(data_dir, output):
    """Fixed calendar rules, no future outcome/forecast error selection."""
    selection = {}
    for split in ('validation', 'test'):
        vectors, ids, manifest = load_split(data_dir, split)
        stamps = timestamps(data_dir, split, manifest)
        # Eligible complete 60+400-second windows, without crossing gaps.
        boundaries = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1])+1, len(ids)]
        valid = np.zeros(len(ids), dtype=bool)
        for start, stop in zip(boundaries[:-1], boundaries[1:]):
            if stop-start >= 460:
                valid[start+59:stop-400] = True
        speed = np.linalg.norm(vectors, axis=1)
        for index, fraction in enumerate((.2, .5, .7)):
            threshold = stamps[0]+(stamps[-1]-stamps[0])*fraction
            eligible = valid & (stamps >= threshold)
            for entry in selection.get(split, []):
                eligible &= np.abs((stamps-np.datetime64(entry['origin_utc']))/
                                   np.timedelta64(1, 's')) >= 86400
            preferred = eligible & (speed >= 5.) & (speed < 10.) if index == 2 else eligible
            candidates = np.flatnonzero(preferred)
            strong_available = bool(len(candidates)) if index == 2 else None
            if not len(candidates):
                candidates = np.flatnonzero(eligible)
            if not len(candidates):
                raise ValueError(f'No eligible separated episode {split}/{index}')
            origin = int(candidates[0])
            name = f'{split}_{index}'
            np.savez_compressed(output/f'{name}.npz', history=vectors[origin-59:origin+1],
                                future=vectors[origin+1:origin+401])
            selection.setdefault(split, []).append({'episode': name, 'origin_utc': str(stamps[origin]),
                'speed_at_origin_mps': float(speed[origin]), 'preferred_5to10_found': strong_available,
                'selection_fraction': fraction, 'file': f'{name}.npz',
                'sha256': sha256(output/f'{name}.npz')})
    return selection


def case_key(row):
    return tuple(row[k] for k in ('split','episode','route','rotation_deg','outage_s','method'))


def selection_scores(rows):
    baseline = {case_key(r)[:-1]: r for r in rows if r['method']=='autopilot'}
    scores = {}
    for name in CONFIGS:
        values = []
        for row in rows:
            if row['method'] != name:
                continue
            reference = baseline[case_key(row)[:-1]]
            values.append(.5*(row['mae_m']/max(1., reference['mae_m'])+
                               row['nav_mae_m']/max(1., reference['nav_mae_m'])))
        if not values:
            raise ValueError('Missing candidate flights')
        scores[name] = float(np.mean(values))
    return scores


def choose(rows, costs):
    if any(row.get('split') != 'validation' for row in rows):
        raise ValueError('Selection accepts validation flights only')
    scores = selection_scores(rows)
    best = min(scores.values())
    eligible = [name for name in CONFIGS if scores[name] <= best*1.01]
    selected = min(eligible, key=lambda n: (costs[n]['inference_median_us'],
                                          costs[n]['loaded_process_rss_bytes'], scores[n], n))
    return {'selected': selected, 'scores': scores, 'within_one_percent': eligible,
            'rule': 'equal route/nav MAE ratios to paired autopilot (1m denominator floor); '
                    'within 1% of best validation score prefer lower measured median inference cost'}


def main(data_dir, output=OUTPUT, max_flights=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    frozen = json.loads((ARTIFACTS/'results.json').read_text(encoding='utf-8'))
    manifest_hash = sha256(Path(data_dir)/'split_manifest.json')
    if manifest_hash != frozen['split_manifest_sha256']:
        raise ValueError('Unexpected dataset')
    protocol = {'version': 1, 'manifest_sha256': manifest_hash, 'seed': 7,
        'configs': {k:list(v) for k,v in CONFIGS.items()}, 'calendar_fractions': [.2,.5,.7],
        'third_episode_preference': 'current speed [5,10) m/s; otherwise first eligible',
        'minimum_episode_separation_s': 86400, 'routes': ['straight','bend'],
        'rotations': [0,90], 'outages_s': [60,240],
        'models': {n:sha256(ARTIFACTS/n) for n in ('results.json','ridge_matched.npz','catboost_depth_5.cbm')},
        'selection_rule': 'equal route/nav ratios to paired baseline; within 1% choose faster inference',
        'selection_uses': 'validation flights only; test never changes selection'}
    path = output/'protocol.json'
    if path.exists() and json.loads(path.read_text(encoding='utf-8')) != protocol:
        raise ValueError('Checkpoint protocol changed; use a fresh output directory')
    atomic_json(path, protocol)
    path = output/'episodes.json'
    if path.exists():
        selections = json.loads(path.read_text(encoding='utf-8'))
        for entries in selections.values():
            for entry in entries:
                if sha256(output/entry['file']) != entry['sha256']:
                    raise ValueError('Episode changed')
    else:
        selections = episodes(Path(data_dir), output)
        atomic_json(path, selections)
    path = output/'runtime.json'
    if path.exists():
        costs = json.loads(path.read_text(encoding='utf-8'))
    else:
        costs = {'autopilot': {'inference_median_us':0., 'loaded_process_rss_bytes':0,
                              'note':'no additional forecaster, not zero total autopilot cost'}}
        for method in CONFIGS:
            if method == 'autopilot':
                continue
            text = subprocess.check_output([sys.executable,'-B','-m','ml_wind.runtime_benchmark',
                                            '--probe',method], text=True)
            costs[method] = json.loads(text)
        atomic_json(path, costs)
    checkpoint = output/'progress.json'
    rows = json.loads(checkpoint.read_text(encoding='utf-8')) if checkpoint.exists() else []
    keys = [case_key(row) for row in rows]
    cases = [(split,entry['episode'],route,rotation,gap,name)
             for split in ('validation','test') for entry in selections[split]
             for route,rotation,gap,name in itertools.product(('straight','bend'), (0,90), (60,240), CONFIGS)]
    if len(set(keys)) != len(keys) or not set(keys).issubset(cases):
        raise ValueError('Invalid checkpoint rows')
    added = 0
    for split,episode,route,rotation,gap,name in cases:
        if (split,episode,route,rotation,gap,name) in keys:
            continue
        if split == 'test':
            selection = choose([r for r in rows if r['split']=='validation'], costs)
            selected_path = output/'selection.json'
            if selected_path.exists() and json.loads(selected_path.read_text(encoding='utf-8')) != selection:
                raise ValueError('Frozen selection changed')
            atomic_json(selected_path, selection)
        control, navigation = CONFIGS[name]
        with np.load(output/f'{episode}.npz', allow_pickle=False) as record:
            row = run_flight(control,record,route,rotation,gap,navigation_method=navigation)
        row.update(method=name, episode=episode, split=split)
        rows.append(row)
        atomic_json(checkpoint, rows)
        added += 1
        print(f'{len(rows)}/{len(cases)} {split} {episode} {route}/{rotation} {gap}s {name}: '
              f'route={row["mae_m"]:.2f} nav={row["nav_mae_m"]:.2f}', flush=True)
        if max_flights is not None and added >= max_flights and len(rows) < len(cases):
            return
    selection = choose([r for r in rows if r['split']=='validation'], costs)
    summaries = {split: {name:{metric:float(np.mean([r[metric] for r in rows
        if r['split']==split and r['method']==name])) for metric in METRICS}
        for name in CONFIGS} for split in ('validation','test')}
    atomic_json(output/'results.json', {'selection':selection,'summary':summaries,
        'test_scores_for_reporting_only':selection_scores([r for r in rows if r['split']=='test']),
        'flight_count':len(rows),'rows':rows})
    with (output/'flights.csv').open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0].keys())
        writer.writeheader(); writer.writerows(rows)
    print(json.dumps({'selection':selection,'summary':summaries},indent=2),flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,default=OUTPUT)
    parser.add_argument('--max-flights',type=int)
    args=parser.parse_args()
    main(args.data_dir,args.output_dir,args.max_flights)
