from pathlib import Path
import json
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

from gustnow import s2gdi_runner as runner


@pytest.fixture
def saved_case(tmp_path, monkeypatch):
    results = tmp_path / 'results'
    derived = tmp_path / 'derived'
    source = results / 'hybrid__case_example'
    source.mkdir(parents=True)
    (derived / 'datasets').mkdir(parents=True)
    static = np.zeros((2, 6))
    fields = {'sites': np.array(['A', 'B']), 'x_static': static}
    np.savez(derived / 'datasets/case_example.npz', **fields,
             time_index=np.zeros(2, dtype=int), dataset_kind=np.array('case'))
    np.savez(source / 'predictions.npz', **fields, mean=np.ones((2, 2)), steps=[0, 1])
    (source / 'run.json').write_text(json.dumps({
        'case': 'hybrid', 'test': 'case_example', 'steps': [0, 1],
        'config': {'ref_lat': 42, 'ref_lon': -75, 'lookback_len': 72,
                   'horizon_len': 72, 'case_studies': {'example': ['2023-03-25 18:00']}}}))
    monkeypatch.setattr(runner, 'load_paths', lambda: SimpleNamespace(results_dir=results, derived_dir=derived))
    return tmp_path


def test_export_only_and_overwrite_guard(saved_case):
    out = saved_case / 'output'
    args = ['--test', 'case_example', '--output-dir', str(out), '--export-only']
    runner.main(args)
    assert json.loads((out / 'run.json').read_text())['status'] == 'exported'
    assert (out / 'stations.nc').exists()
    with pytest.raises(FileExistsError):
        runner.main(args)


def test_failed_subprocess_not_marked_complete(saved_case, monkeypatch):
    monkeypatch.setattr(runner, 'verify_dependency', lambda root: None)
    calls = []
    def failed(command, **kwargs):
        calls.append((command, kwargs))
        raise RuntimeError('intentional subprocess failure')
    monkeypatch.setattr(runner.subprocess, 'run', failed)
    out = saved_case / 'failed'
    with pytest.raises(RuntimeError):
        runner.main(['--test', 'case_example', '--output-dir', str(out),
                     '--s2gdi-python', __import__('sys').executable])
    assert not out.exists()
    partial = next(saved_case.glob('failed.pending-*'))
    assert (partial / 'failure.json').exists()
    assert not (partial / 'run.json').exists()
    assert isinstance(calls[0][0], list)
    assert Path(calls[0][1]['cwd']).is_absolute()


def test_missing_archive_does_not_refit(saved_case):
    (saved_case / 'results/hybrid__case_example/predictions.npz').unlink()
    with pytest.raises(FileNotFoundError, match='no refitting'):
        runner.main(['--test', 'case_example', '--output-dir', str(saved_case / 'out'), '--export-only'])


def test_dependency_pin_rejects_wrong_commit(monkeypatch, tmp_path):
    monkeypatch.setattr(runner, 'git', lambda *args: 'wrong')
    with pytest.raises(ValueError, match='commit'):
        runner.verify_dependency(tmp_path)


def test_dependency_hash_rejects_corruption(monkeypatch, tmp_path):
    monkeypatch.setattr(runner, 'git', lambda root, *args: runner.PUBLIC_COMMIT if args[0] == 'rev-parse' else '')
    monkeypatch.setattr(runner, 'ASSETS', {'asset': 'wrong'})
    (tmp_path / 'asset').write_bytes(b'corrupt')
    with pytest.raises(ValueError, match='hash'):
        runner.verify_dependency(tmp_path)


def test_validate_output_times_and_mask(tmp_path):
    root = tmp_path / 'public'
    mask_path = root / 'data/regions/New_York/static/mask_2d.nc'
    mask_path.parent.mkdir(parents=True)
    mask = np.ones((256, 288), dtype=bool)
    mask[0, 0] = False
    xr.Dataset({'mask': (('y', 'x'), mask)}).to_netcdf(mask_path)
    times = np.array(['2023-03-26T00:05'], dtype='datetime64[ns]')
    stations = xr.Dataset(coords={'time': times})
    values = np.ones((1, 256, 288))
    output = xr.Dataset({'i10fg': (('time', 'y', 'x'), values)}, coords={'time': times})
    path = tmp_path / 'out.nc'
    output.to_netcdf(path)
    with pytest.raises(ValueError, match='mask'):
        runner.validate_output(path, stations, root)
    output.i10fg.values[:, 0, 0] = 0
    output.to_netcdf(path)
    assert runner.validate_output(path, stations, root)['frames'] == 1
    stations = stations.assign_coords(time=times + np.timedelta64(5, 'm'))
    with pytest.raises(ValueError, match='times'):
        runner.validate_output(path, stations, root)
