"""Fresh-process full RSS and CPU inference cost; does not measure electrical energy."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time


def probe(method):
    import psutil
    process = psutil.Process()
    baseline = process.memory_info().rss
    start = time.perf_counter()
    from ml_wind.forecast import WindForecaster, ARTIFACTS
    import numpy as np
    model = WindForecaster(method)
    load_s = time.perf_counter()-start
    loaded_rss = process.memory_info().rss
    history = np.column_stack((np.linspace(.2, 1., 60), np.linspace(-1., .3, 60)))
    for _ in range(50):
        model.predict(history)
    wall = []
    for _ in range(1000):
        start = time.perf_counter_ns()
        model.predict(history)
        wall.append((time.perf_counter_ns()-start)/1000.)
    # Windows process CPU clocks may advance in ~15.6ms ticks. A short
    # persistence loop can otherwise misleadingly report zero CPU consumption.
    cpu_calls = 0
    cpu_wall_start = time.perf_counter()
    start_cpu = time.process_time()
    while time.perf_counter()-cpu_wall_start < .5:
        for _ in range(100):
            model.predict(history)
        cpu_calls += 100
    cpu_us = (time.process_time()-start_cpu)*1e6/cpu_calls
    report = json.loads((ARTIFACTS/'results.json').read_text(encoding='utf-8'))
    name = 'ridge_matched' if method == 'ridge' else method
    filename = report['validation_selection']['selected_models'][name].get('file')
    return {'method': method, 'load_with_imports_s': load_s, 'python_baseline_rss_bytes': baseline,
        'loaded_process_rss_bytes': loaded_rss, 'final_process_rss_bytes': process.memory_info().rss,
        'model_file_bytes': (ARTIFACTS/filename).stat().st_size if filename else 0,
        'inference_median_us': float(np.median(wall)), 'inference_p95_us': float(np.quantile(wall, .95)),
        'cpu_us_per_prediction': cpu_us, 'repeats': 1000, 'warmup': 50,
        'cpu_measurement_calls': cpu_calls, 'cpu_measurement_minimum_wall_s': .5,
        'python': sys.version, 'energy_joules': None,
        'energy_note': 'No power measurement. Energy requires measured incremental power * wall duration.'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--probe', choices=('persistence', 'ema', 'kalman', 'ridge', 'catboost'))
    args = parser.parse_args()
    if args.probe:
        print(json.dumps(probe(args.probe)))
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
