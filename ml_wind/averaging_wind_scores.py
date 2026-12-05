"""Full shared test wind metrics, after the flight-validation weight is frozen."""
import argparse
import json
from pathlib import Path
import numpy as np
from ml_wind.forecast import ARTIFACTS,HORIZONS,WindForecaster
from ml_wind.long_horizon_experiment import iter_windows,ScalarMetrics,atomic_json
from ml_wind.long_train import load_split,sha256
from ml_wind.averaging_experiment import OUTPUT,WEIGHTS


def main(data_dir,output=OUTPUT):
    output=Path(output);data_dir=Path(data_dir)
    selected=json.loads((output/'selection.json').read_text(encoding='utf-8'))
    protocol=json.loads((output/'protocol.json').read_text(encoding='utf-8'))
    if sha256(data_dir/'split_manifest.json')!=protocol['manifest_sha256']:raise ValueError('Dataset mismatch')
    names=('persistence','ema','kalman','ridge','catboost')
    models={n:WindForecaster(n) for n in names}
    blends=tuple(dict.fromkeys(('blend50',selected['method'])))
    banks={n:{h:ScalarMetrics() for h in HORIZONS} for n in (*names,*blends)}
    values,ids,_=load_split(data_dir,'test')
    count=0
    for batch,(x,delta,latest,segment,origins) in enumerate(iter_windows(values,ids)):
        histories=segment[origins[:,None]-np.arange(59,-1,-1)]
        target=delta.reshape(-1,len(HORIZONS),2)+latest[:,None,:]
        predictions={n:models[n].predict_batch(x,latest,histories) for n in names}
        for n in blends:
            w=WEIGHTS[n]
            predictions[n]=w*predictions['ridge']+(1-w)*predictions['ema']
        for n,prediction in predictions.items():
            for i,h in enumerate(HORIZONS):banks[n][h].add(target[:,i],prediction[:,i])
        count+=len(x)
        if batch%100==0:print(f'Wind test: {count:,} common windows',flush=True)
    atomic_json(output/'wind_metrics.json',dict(examples_per_horizon=count,
        selection_sha256=sha256(output/'selection.json'),manifest_sha256=protocol['manifest_sha256'],
        weight_selected_by='flight validation; these test wind metrics do not retune weights',
        metrics={n:{str(h):bank.report() for h,bank in horizons.items()} for n,horizons in banks.items()},
        warnings=['same historical source test, not an external station',
                  'Auto is stateful and not included in this static full-test wind table',
                  'angular losses share target-only mask; undefined prediction direction gets 180 degrees']))
    print('Saved full-test wind metrics',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data-dir',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,default=OUTPUT);a=p.parse_args();main(a.data_dir,a.output_dir)
