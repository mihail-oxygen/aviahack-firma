"""Export an explicit, self-contained allowlist of synthetic inputs and reader code."""
import argparse
import json
from pathlib import Path
import zipfile
from .model_input import SyntheticCoverage
from .synthetic import ROOT, sha256


def export(output):
    ds = SyntheticCoverage()
    destination = Path(output)
    if not destination.is_absolute():
        destination = ROOT / destination
    if destination.exists():
        raise FileExistsError(f'Choose a new destination; already exists: {destination}')
    paths = {
        'config/connectivity_demo.json', ds.cfg['scope']['boundary_file'],
        ds.cfg['scope']['reference_file'],
        'coverage/__init__.py', 'coverage/model_input.py', 'coverage/synthetic.py',
        'coverage/validate_synthetic.py', 'coverage/preview_synthetic.py',
        'coverage/export_synthetic.py', 'coverage/requirements-synthetic.txt',
        'tests/test_synthetic.py', 'tests/test_synthetic_reader.py',
        'docs/ARCHITECTURE.md', 'docs/DATASET_HANDOFF.md',
    }
    prefix = ds.cfg['outputs']['directory']
    for entry in ds.manifest['files'].values():
        paths.add(f"{prefix}/{entry['path']}")
    for name in ['manifest.json', 'data_dictionary.json', 'README.md', 'validation.json',
                 'audit_report.json', 'preview_100m.png']:
        candidate = f'{prefix}/{name}'
        if (ROOT / candidate).is_file():
            paths.add(candidate)
    entries = []
    for relative in sorted(paths):
        path = ROOT / relative
        if not path.is_file():
            raise FileNotFoundError(f'Missing required handoff file: {relative}')
        entries.append({'path': relative, 'bytes': path.stat().st_size, 'sha256': sha256(path)})
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        with zipfile.ZipFile(destination, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
            for entry in entries:
                relative = entry['path']
                compression = zipfile.ZIP_STORED if relative.endswith(('.gz', '.png')) else zipfile.ZIP_DEFLATED
                archive.write(ROOT / relative, relative, compress_type=compression)
            archive.writestr('ZIP_MANIFEST.json', json.dumps({
                'schema_version': 1, 'data_kind': 'synthetic', 'scenario_id': ds.cfg['scenario_id'],
                'files': entries}, ensure_ascii=False, indent=2))
        with zipfile.ZipFile(destination) as archive:
            failed = archive.testzip()
            if failed is not None:
                raise ValueError(f'Archive CRC failed: {failed}')
        checksum = sha256(destination)
        destination.with_suffix(destination.suffix + '.sha256').write_text(
            f'{checksum}  {destination.name}\n', encoding='ascii')
    except Exception:
        destination.unlink(missing_ok=True)
        raise
    print(json.dumps({'archive': str(destination), 'files': len(entries),
                      'bytes': destination.stat().st_size, 'sha256': checksum}, indent=2))
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    export(parser.parse_args().output)


if __name__ == '__main__':
    main()
