"""Run pinned public S2G-DI in its own environment, without fitting TabPFN."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import xarray as xr

from gustnow.config import REPO_ROOT, load_paths
from gustnow.s2gdi_export import export_case

PUBLIC_COMMIT = '1bf903030a4ab9c30f00dc16dffe2fe721d99f89'
HUB_COMMIT = '95d473b59247e392ee0447073fbcc8c6ca2c88ad'
RUN = 'checkpoints/New_York_v3/URMA/i10fg/UNet/orography/2018-2021/42/75-random-stations-per-sample/MaskedCharbonnierLoss/standard/gelu-42'
ASSETS = {
    RUN + '/run_config.yaml': '0d72184237887acfb6e78560c3a97d137897fd8ede1baa88f6b8cebc1c75bb5a',
    RUN + '/best_model.pt': '442951495abb13915bb95a2a3753f47f7361d61a38581725f81db1560ceb3140',
    'data/regions/New_York/static/mask_2d.nc': '15744c47aa259cd41295b3064da0c1c56eb7a47936866e3d56d970d10c60358c',
    'data/regions/New_York/reference/URMA/orography.nc': 'e38529b0ac36a3d12d0eab0a91f87fcfaa38103fe4e6a2b9f0b40ed8eef5cc57',
    'data/regions/New_York/reference/URMA/urma_stats_NYS_2018_2021.nc': '93ce4b56d54c343a8f689e273a6126aea23262cc4dd6da9b18d3ba6000ac95d9',
}


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def git(root, *args):
    return subprocess.check_output(['git', '-C', str(root), *args], text=True).strip()


def verify_dependency(root):
    if git(root, 'rev-parse', 'HEAD') != PUBLIC_COMMIT:
        raise ValueError('Public S2G-DI commit does not match pinned release')
    if git(root, 'status', '--porcelain', '--untracked-files=no'):
        raise ValueError('Public S2G-DI tracked files have local changes')
    for name, expected in ASSETS.items():
        if sha256(root / name) != expected:
            raise ValueError(f'S2G-DI asset hash mismatch: {name}')


def load_npz(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def validate_output(path, stations, root):
    with xr.open_dataset(path) as output, xr.open_dataset(
            root / 'data/regions/New_York/static/mask_2d.nc') as mask_ds:
        if not np.array_equal(output.time.values, stations.time.values):
            raise ValueError('S2G-DI output valid times differ from exported input')
        values = output.i10fg.transpose('time', ...).values
        mask = np.asarray(next(iter(mask_ds.data_vars.values())).values).astype(bool).squeeze()
        if values.shape != (stations.sizes['time'], 256, 288):
            raise ValueError('Unexpected S2G-DI output grid')
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError('Output contains nonfinite or negative gusts')
        if np.any(values[:, ~mask] != 0):
            raise ValueError('Output does not respect corrected buffered mask')
        return {'frames': values.shape[0], 'mask_cells': int(mask.sum()),
                'minimum': float(values.min()), 'maximum': float(values.max())}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', default='hybrid')
    parser.add_argument('--test', default='case_20230326_0000')
    parser.add_argument('--s2gdi-dir', type=Path, default=REPO_ROOT / 'external/S2G-DI')
    parser.add_argument('--s2gdi-python', type=Path)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--leads', type=int, nargs='+', help='Lead minutes, not zero-based steps')
    parser.add_argument('--export-only', action='store_true')
    parser.add_argument('--observed-reference', action='store_true')
    args = parser.parse_args(argv)
    paths = load_paths()
    run_path = paths.results_dir / f'{args.case}__{args.test}' / 'run.json'
    archive_path = run_path.parent / 'predictions.npz'
    dataset_path = paths.derived_dir / 'datasets' / f'{args.test}.npz'
    run = json.loads(run_path.read_text())
    if run.get('case') != args.case or run.get('test') != args.test:
        raise ValueError('Saved run identity does not match requested case/test')
    data = load_npz(dataset_path)
    if args.observed_reference:
        predictions = {'mean': data['y'][:, run['steps']], 'steps': np.array(run['steps']),
                       'sites': data['sites'], 'x_static': data['x_static']}
    else:
        if not archive_path.exists():
            raise FileNotFoundError(f'Saved forecast archive required; no refitting performed: {archive_path}')
        predictions = load_npz(archive_path)
    stations = export_case(predictions, data, run)
    if args.observed_reference:
        stations.attrs['source_product'] = 'Observed reference, not TabPFN forecasts'
    if args.leads:
        if len(set(args.leads)) != len(args.leads) or not set(args.leads) <= set(stations.lead_minutes.values):
            raise ValueError('Requested leads must be unique and present in the archive')
        stations = stations.isel(time=np.flatnonzero(np.isin(stations.lead_minutes, args.leads)))
    destination = args.output_dir.resolve()
    root = args.s2gdi_dir.resolve()
    if destination.exists():
        raise FileExistsError(f'Refusing to overwrite {destination}')
    if not args.export_only:
        if args.s2gdi_python is None or not args.s2gdi_python.is_file():
            raise ValueError('Provide the separate S2G-DI environment --s2gdi-python')
        verify_dependency(root)
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=destination.name + '.pending-', dir=destination.parent))
    command = None
    try:
        input_path = staging / 'stations.nc'
        stations.to_netcdf(input_path)
        checks = None
        station_report = None
        if not args.export_only:
            subprocess.run([str(args.s2gdi_python.resolve()),
                            str(REPO_ROOT / 'scripts/s2gdi_station_preflight.py'),
                            str(root), str(input_path), str(staging / 'station_report.json')],
                           cwd=root, check=True)
            station_report = json.loads((staging / 'station_report.json').read_text())
            command = [str(args.s2gdi_python.resolve()), 'scripts/inference/inference.py',
                       '--run-dir', str(root / RUN), '--override', 'configs/deployment_station_inference.yaml',
                       '--set', f'inference.station_observations_path={input_path}',
                       '--set', f'inference.prediction_dir={staging}',
                       '--set', 'inference.runtime.batch_size=2',
                       '--set', 'inference.use_input_times=true',
                       '--set', 'inference.output_name=gridded_gust.nc',
                       '--set', f'inference.stats_path={root / "data/regions/New_York/reference/URMA/urma_stats_NYS_2018_2021.nc"}']
            with (staging / 'inference.log').open('w') as log:
                subprocess.run(command, cwd=root, stdout=log, stderr=subprocess.STDOUT, check=True)
            checks = validate_output(staging / 'gridded_gust.nc', stations, root)
            with xr.open_dataset(staging / 'gridded_gust.nc') as source:
                product = source.load()
            with xr.open_dataset(root / 'data/regions/New_York/reference/URMA/orography.nc') as grid:
                for coordinate in ('latitude', 'longitude'):
                    if not np.array_equal(product[coordinate].values, grid[coordinate].values):
                        raise ValueError(f'Output {coordinate} differs from pinned URMA grid')
            product['forecast_reference_time'] = stations.forecast_reference_time
            product['lead_minutes'] = stations.lead_minutes
            product.i10fg.attrs['units'] = 'm s-1'
            product.attrs.update(source_product=stations.attrs['source_product'],
                                 public_commit=PUBLIC_COMMIT, hub_commit=HUB_COMMIT,
                                 output_policy='Nonnegative clipped gust; zero outside buffered mask')
            product.to_netcdf(staging / 'annotated.nc')
            (staging / 'annotated.nc').replace(staging / 'gridded_gust.nc')
        provenance = {
            'status': 'exported' if args.export_only else 'complete',
            'source_product': stations.attrs['source_product'],
            'consumer_commit': git(REPO_ROOT, 'rev-parse', 'HEAD'),
            'consumer_changes': git(REPO_ROOT, 'status', '--porcelain'),
            'integration_source_hashes': {name: sha256(REPO_ROOT / name) for name in (
                'src/gustnow/s2gdi_export.py', 'src/gustnow/s2gdi_runner.py',
                'scripts/12_grid_nowcast.py', 'scripts/s2gdi_station_preflight.py')},
            'public_commit': PUBLIC_COMMIT, 'hub_commit': HUB_COMMIT,
            'verified_assets': None if args.export_only else ASSETS,
            'batch_size': 2, 'command': command, 'checks': checks,
            'station_report': station_report,
            'sources': {str(p): sha256(p) for p in
                        ([run_path, dataset_path] if args.observed_reference else [run_path, dataset_path, archive_path])},
            'valid_times': stations.time.values.astype(str).tolist(),
            'finite_station_values_per_frame': np.isfinite(stations.i10fg.values).sum(axis=0).tolist(),
            'negative_input_values': int((stations.i10fg.values < 0).sum()),
            'artifacts': {p.name: sha256(p) for p in staging.glob('*.nc')},
        }
        (staging / 'run.json').write_text(json.dumps(provenance, indent=2) + '\n')
        staging.rename(destination)
    except Exception as error:
        (staging / 'failure.json').write_text(json.dumps({'status': 'failed', 'error': str(error), 'command': command}, indent=2) + '\n')
        raise
    print(destination)


if __name__ == '__main__':
    main()
