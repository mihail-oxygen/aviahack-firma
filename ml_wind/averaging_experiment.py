"""Paired comparison of fixed convex ensembles; weights selected on validation."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import itertools
import json
from pathlib import Path
import shutil
import subprocess
import sys
import numpy as np
from ml_wind.forecast import ARTIFACTS
from ml_wind.long_train import sha256
from ml_wind.long_horizon_experiment import atomic_json
from ml_wind.online_experiment import METRICS, score, key
from ml_wind.review_flights import run_flight

OUTPUT=Path(__file__).with_name('averaging_artifacts')
SOURCE=Path(__file__).with_name('online_artifacts')
WEIGHTS={'blend25':.25,'blend50':.5,'blend75':.75}
FIXED=('autopilot','persistence','ema','kalman','ridge','catboost','auto')


def choose(rows):
    if any(r['split']!='validation' for r in rows): raise ValueError('Validation only')
    scores={name:score(rows,name) for name in WEIGHTS}
    name=min(scores,key=lambda n:(scores[n],abs(WEIGHTS[n]-.5)))
    return dict(method=name,ridge_weight=WEIGHTS[name],validation_scores=scores,
                rule='minimum equal route/nav MAE ratios to paired Ridge; exact tie prefers 50/50')


def run_case(case):
    split,entry,route,rotation,gap,name,folder,margin=case
    method='blend' if name in WEIGHTS else name
    with np.load(Path(folder)/entry['file'],allow_pickle=False) as record:
        row=run_flight(method,record,route,rotation,gap,connected_s=360,
                       online_margin=margin,ridge_weight=WEIGHTS.get(name,.5))
    row.update(split=split,episode=entry['episode'],method=name)
    return row


def main(output=OUTPUT,workers=2,max_flights=None):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    source=json.loads((SOURCE/'protocol.json').read_text(encoding='utf-8'))
    margin=float(json.loads((SOURCE/'selection.json').read_text(encoding='utf-8'))['margin'])
    models={n:sha256(ARTIFACTS/n) for n in ('ridge_matched.npz','catboost_depth_5.cbm','results.json')}
    for n,h in source['models'].items():
        if models[n]!=h:raise ValueError('Models differ from source experiment')
    protocol=dict(version=1,weights=WEIGHTS,source_protocol_sha256=sha256(SOURCE/'protocol.json'),
        manifest_sha256=source['manifest_sha256'],models=models,auto_margin=margin,
        connected_s=360,outages_s=[60,240],routes=['straight','bend'],rotations=[0,90],seed=7,
        sigma_rule='convex sum of validation RMSE; no independence assumption',
        selection='validation balanced route/nav ratios to Ridge, no test retuning',
        promotion_gate='>=2% score gain vs best Ridge/EMA on both splits, nav_max_m deterioration <=5%')
    path=output/'protocol.json'
    if path.exists() and json.loads(path.read_text(encoding='utf-8'))!=protocol:raise ValueError('Protocol mismatch')
    atomic_json(path,protocol)
    episodes=json.loads((SOURCE/'episodes.json').read_text(encoding='utf-8'))
    for entries in episodes.values():
        for entry in entries:
            if sha256(SOURCE/entry['file'])!=entry['sha256']:raise ValueError('Changed source episode')
            target=output/entry['file']
            if not target.exists():shutil.copyfile(SOURCE/entry['file'],target)
            if sha256(target)!=entry['sha256']:raise ValueError('Changed cached episode')
    atomic_json(output/'episodes.json',episodes)
    path=output/'progress.json'
    rows=json.loads(path.read_text(encoding='utf-8')) if path.exists() else []
    done={key(r) for r in rows}
    if len(done)!=len(rows):raise ValueError('Duplicate checkpoint')
    added=0
    for split in ('validation','test'):
        selected=choose([r for r in rows if r['split']=='validation']) if split=='test' else None
        if selected:
            path=output/'selection.json'
            if path.exists() and json.loads(path.read_text(encoding='utf-8'))!=selected:raise ValueError('Frozen selection changed')
            atomic_json(path,selected)
        names=('ridge','ema',*WEIGHTS) if split=='validation' else tuple(dict.fromkeys((*FIXED,'blend50',selected['method'])))
        cases=[(split,e,r,a,g,n,str(output),margin) for e,r,a,g,n in itertools.product(
               episodes[split],('straight','bend'),(0,90),(60,240),names)]
        valid_keys={(split,c[1]['episode'],*c[2:6]) for c in cases}
        if not {key(r) for r in rows if r['split']==split}.issubset(valid_keys):raise ValueError('Checkpoint contains unknown cases')
        pending=[c for c in cases if (split,c[1]['episode'],*c[2:6]) not in done]
        if max_flights is not None:pending=pending[:max(0,max_flights-added)]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for row in pool.map(run_case,pending,chunksize=1):
                rows.append(row);done.add(key(row));added+=1
                atomic_json(output/'progress.json',rows)
                print(f'{len(rows)} completed: {key(row)} route={row["mae_m"]:.2f} nav={row["nav_mae_m"]:.2f}',flush=True)
        if max_flights is not None and added>=max_flights:return
    selected=choose([r for r in rows if r['split']=='validation'])
    scores={};summary={};gate=[]
    for split in ('validation','test'):
        subset=[r for r in rows if r['split']==split];names=sorted({r['method'] for r in subset})
        scores[split]={n:score(subset,n) for n in names}
        summary[split]={n:{m:float(np.mean([r[m] for r in subset if r['method']==n])) for m in METRICS} for n in names}
        fixed=min(('ridge','ema'),key=lambda n:scores[split][n]); blend=selected['method']
        gate.append(scores[split][blend]<=.98*scores[split][fixed] and
                    summary[split][blend]['nav_max_m']<=1.05*summary[split][fixed]['nav_max_m'])
    atomic_json(output/'results.json',dict(flight_count=len(rows),selection=selected,scores=scores,
                summary=summary,promotion_gate_passed=all(gate),rows=rows))
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with (output/'flights.csv').open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        writer.writerows({k:json.dumps(v) if isinstance(v,(list,dict)) else v for k,v in row.items()} for row in rows)
    costs={}
    cost_names=tuple(dict.fromkeys(('persistence','ema','kalman','ridge','catboost','auto','blend50',selected['method'])))
    for name in cost_names:
        command=[sys.executable,'-B','-m','ml_wind.runtime_benchmark','--probe','blend' if name in WEIGHTS else name]
        if name in WEIGHTS: command+=['--ridge-weight',str(WEIGHTS[name])]
        costs[name]=json.loads(subprocess.check_output(command,text=True))
    atomic_json(output/'runtime.json',costs)
    print(json.dumps(dict(selection=selected,scores=scores,promotion_gate_passed=all(gate)),indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=OUTPUT)
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--max-flights',type=int)
    args=parser.parse_args();main(args.output_dir,args.workers,args.max_flights)
