"""Frozen online-policy validation and held-out flight experiment (no ML fitting)."""
import argparse
import csv
import itertools
import json
from pathlib import Path
import numpy as np
from ml_wind.forecast import ARTIFACTS
from ml_wind.long_train import load_split, sha256
from ml_wind.long_horizon_experiment import atomic_json
from ml_wind.review_experiment import timestamps
from ml_wind.review_flights import run_flight

OUTPUT=Path(__file__).with_name('online_artifacts')
BASELINES=('ridge','ema','shadow')
POLICIES={'auto10':.1,'auto20':.2}
METRICS=('mae_m','rmse_m','max_deviation_m','final_deviation_m','outage_mae_m',
         'nav_mae_m','nav_rmse_m','nav_max_m','nav_final_m','prediction_compute_s','compute_s','cpu_s')


def build_episodes(data_dir, output):
    selected={}
    for split in ('validation','test'):
        values,ids,manifest=load_split(data_dir,split)
        stamps=timestamps(data_dir,split,manifest)
        ends=np.r_[0,np.flatnonzero(ids[1:]!=ids[:-1])+1,len(ids)]
        eligible=np.zeros(len(values),dtype=bool)
        for start,stop in zip(ends[:-1],ends[1:]):
            if stop-start>=685: eligible[start+59:stop-625]=True
        speed=np.linalg.norm(values,axis=1)
        selected[split]=[]
        for index,fraction in enumerate((.35,.65,.9)):
            mask=eligible & (stamps>=stamps[0]+(stamps[-1]-stamps[0])*fraction)
            for entry in selected[split]:
                mask &= np.abs((stamps-np.datetime64(entry['origin_utc']))/np.timedelta64(1,'s'))>=86400
            preference=mask & (speed>=5.) & (speed<10.) if index==2 else mask
            candidates=np.flatnonzero(preference)
            preferred=bool(len(candidates)) if index==2 else None
            if not len(candidates): candidates=np.flatnonzero(mask)
            if not len(candidates): raise ValueError(f'No eligible episode {split}/{index}')
            origin=int(candidates[0]); name=f'{split}_{index}'
            future=values[origin+1:origin+626]
            # Environment-only safety: static 8km route buffer must last the replay.
            if float(np.linalg.norm(future,axis=1).sum())>=8000:
                raise ValueError('Replay may finish route before time horizon; inspect source extremes')
            np.savez_compressed(output/f'{name}.npz',history=values[origin-59:origin+1],future=future)
            selected[split].append(dict(episode=name,origin_utc=str(stamps[origin]),
                speed_at_origin_mps=float(speed[origin]),fraction=fraction,
                preferred_5to10_found=preferred,file=f'{name}.npz',sha256=sha256(output/f'{name}.npz')))
    return selected


def key(row):
    return tuple(row[k] for k in ('split','episode','route','rotation_deg','outage_s','method'))


def score(rows, name):
    baseline={key(r)[:-1]:r for r in rows if r['method']=='ridge'}
    values=[]
    for r in rows:
        if r['method']!=name: continue
        b=baseline[key(r)[:-1]]
        values.append(.5*(r['mae_m']/max(1.,b['mae_m'])+r['nav_mae_m']/max(1.,b['nav_mae_m'])))
    if not values: raise ValueError(f'No rows for {name}')
    return float(np.mean(values))


def choose(rows):
    if any(r['split']!='validation' for r in rows): raise ValueError('Validation only')
    scores={name:score(rows,name) for name in POLICIES}
    name=min(scores,key=lambda n:(scores[n],-POLICIES[n]))
    return dict(policy=name,margin=POLICIES[name],validation_scores=scores,
                rule='lowest balanced route/nav ratio to paired Ridge; exact tie prefers wider margin')


def main(data_dir,output=OUTPUT,max_flights=None):
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    metadata=json.loads((ARTIFACTS/'results.json').read_text(encoding='utf-8'))
    manifest_hash=sha256(Path(data_dir)/'split_manifest.json')
    if manifest_hash!=metadata['split_manifest_sha256']: raise ValueError('Dataset mismatch')
    protocol=dict(version=2,manifest_sha256=manifest_hash,connected_s=360,outages_s=[60,240],
        routes=['straight','bend'],rotations=[0,90],seed=7,
        policy_margins=POLICIES,absolute_gain_floor_mps=.02,streak=3,min_pairs=3,
        cooldown_s=60,window_pairs_per_horizon=20,issue_period_s=10,
        target_rule='target strictly after delivery/computation; maturity at acquisition; switching at delivery',
        episode_calendar_fractions=[.35,.65,.9],future_seconds=625,
        models={n:sha256(ARTIFACTS/n) for n in ('ridge_matched.npz','results.json')},
        promotion_gate='auto improves balanced score >=2% vs best fixed method on both splits, '
            'and does not increase mean nav_max_m >5% vs best fixed on either split')
    path=output/'protocol.json'
    if path.exists() and json.loads(path.read_text(encoding='utf-8'))!=protocol:
        raise ValueError('Protocol mismatch')
    atomic_json(path,protocol)
    path=output/'episodes.json'
    if not path.exists(): atomic_json(path,build_episodes(Path(data_dir),output))
    episodes=json.loads(path.read_text(encoding='utf-8'))
    for entries in episodes.values():
        for entry in entries:
            if sha256(output/entry['file'])!=entry['sha256']: raise ValueError('Changed episode')
    path=output/'progress.json'
    rows=json.loads(path.read_text(encoding='utf-8')) if path.exists() else []
    done={key(r) for r in rows}
    if len(done)!=len(rows): raise ValueError('Duplicate results')
    added=0
    for split in ('validation','test'):
        selection=choose([r for r in rows if r['split']=='validation']) if split=='test' else None
        if selection:
            target=output/'selection.json'
            if target.exists() and json.loads(target.read_text(encoding='utf-8'))!=selection:
                raise ValueError('Frozen policy changed')
            atomic_json(target,selection)
        names=(*BASELINES,*POLICIES) if split=='validation' else (*BASELINES,selection['policy'])
        for entry,route,rotation,gap,name in itertools.product(episodes[split],('straight','bend'),(0,90),(60,240),names):
            case=(split,entry['episode'],route,rotation,gap,name)
            if case in done: continue
            method='auto' if name in POLICIES else name
            with np.load(output/entry['file'],allow_pickle=False) as record:
                row=run_flight(method,record,route,rotation,gap,connected_s=360,
                               online_margin=POLICIES.get(name,.1))
            row.update(split=split,episode=entry['episode'],method=name)
            rows.append(row);done.add(case);added+=1;atomic_json(path,rows)
            print(f'{len(rows)}/216 {case}: route={row["mae_m"]:.2f} nav={row["nav_mae_m"]:.2f}',flush=True)
            if max_flights is not None and added>=max_flights: return
    selection=choose([r for r in rows if r['split']=='validation'])
    summaries={};scores={};gate=[]
    for split in ('validation','test'):
        subset=[r for r in rows if r['split']==split]
        names=sorted({r['method'] for r in subset})
        scores[split]={n:score(subset,n) for n in names}
        summaries[split]={n:{m:float(np.mean([r[m] for r in subset if r['method']==n])) for m in METRICS} for n in names}
        best=min(('ridge','ema'),key=lambda n:scores[split][n])
        auto=selection['policy']
        gate.append(scores[split][auto]<=.98*scores[split][best] and
                    summaries[split][auto]['nav_max_m']<=1.05*summaries[split][best]['nav_max_m'])
    atomic_json(output/'results.json',dict(flight_count=len(rows),selection=selection,
        scores=scores,summary=summaries,promotion_gate_passed=all(gate),rows=rows))
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with (output/'flights.csv').open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        writer.writerows({k:json.dumps(v) if isinstance(v,(list,dict)) else v for k,v in row.items()} for row in rows)
    print(json.dumps(dict(selection=selection,scores=scores,promotion_gate_passed=all(gate)),indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,default=OUTPUT)
    parser.add_argument('--max-flights',type=int)
    args=parser.parse_args();main(args.data_dir,args.output_dir,args.max_flights)
