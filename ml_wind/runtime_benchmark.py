"""Fresh-process full RSS and CPU inference cost; does not measure electrical energy."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time


def probe(method, ridge_weight=None):
    import psutil
    process = psutil.Process()
    baseline = process.memory_info().rss
    start = time.perf_counter()
    from ml_wind.forecast import WindForecaster, ARTIFACTS
    import numpy as np
    parts = method.split('+')
    if method in ('auto','shadow'):
        from ml_wind.online import OnlineWindForecaster
        model = OnlineWindForecaster(shadow=method=='shadow')
    elif method=='blend':
        from ml_wind.averaging import AveragingWindForecaster,selected_weight
        model=AveragingWindForecaster(selected_weight() if ridge_weight is None else ridge_weight)
    else:
        model = WindForecaster(parts[0])
    secondary = WindForecaster(parts[1]) if len(parts) == 2 else None
    def predict(history):
        value = model.predict(history)
        if secondary is not None:
            return value, secondary.predict(history)
        return value
    load_s = time.perf_counter()-start
    loaded_rss = process.memory_info().rss
    history = np.column_stack((np.linspace(.2, 1., 60), np.linspace(-1., .3, 60)))
    for _ in range(50):
        predict(history)
    wall = []
    for _ in range(1000):
        start = time.perf_counter_ns()
        predict(history)
        wall.append((time.perf_counter_ns()-start)/1000.)
    # Windows process CPU clocks may advance in ~15.6ms ticks. A short
    # persistence loop can otherwise misleadingly report zero CPU consumption.
    cpu_calls = 0
    cpu_wall_start = time.perf_counter()
    start_cpu = time.process_time()
    while time.perf_counter()-cpu_wall_start < .5:
        for _ in range(100):
            predict(history)
        cpu_calls += 100
    cpu_us = (time.process_time()-start_cpu)*1e6/cpu_calls
    report = json.loads((ARTIFACTS/'results.json').read_text(encoding='utf-8'))
    names = ('ridge','ema') if method in ('auto','shadow','blend') else parts
    filenames = {report['validation_selection']['selected_models'][
        'ridge_matched' if name == 'ridge' else name].get('file') for name in names}
    return {'method': method, 'load_with_imports_s': load_s, 'python_baseline_rss_bytes': baseline,
        'ridge_weight':getattr(model,'ridge_weight',None),
        'loaded_process_rss_bytes': loaded_rss, 'final_process_rss_bytes': process.memory_info().rss,
        'model_file_bytes': sum((ARTIFACTS/name).stat().st_size for name in filenames if name),
        'inference_median_us': float(np.median(wall)), 'inference_p95_us': float(np.quantile(wall, .95)),
        'cpu_us_per_prediction': cpu_us, 'repeats': 1000, 'warmup': 50,
        'cpu_measurement_calls': cpu_calls, 'cpu_measurement_minimum_wall_s': .5,
        'python': sys.version, 'energy_joules': None,
        'energy_note': 'No power measurement. Energy requires measured incremental power * wall duration.'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--probe', choices=('persistence', 'ema', 'kalman', 'ridge', 'catboost',
                                           'ridge+ema', 'ema+ridge','auto','shadow','blend'))
    parser.add_argument('--ridge-weight',type=float)
    args = parser.parse_args()
    if args.probe:
        print(json.dumps(probe(args.probe,args.ridge_weight)))
    else:
        output = Path(__file__).with_name('review_artifacts')
        output.mkdir(exist_ok=True)
        results = {}
        for method in ('persistence', 'ema', 'kalman', 'ridge', 'catboost'):
            text = subprocess.check_output([sys.executable, '-B', '-m', 'ml_wind.runtime_benchmark',
                                            '--probe', method], text=True)
            results[method] = json.loads(text)
            print(f'{method}: {results[method]["inference_median_us"]:.1f} us', flush=True)
        (output/'runtime.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
