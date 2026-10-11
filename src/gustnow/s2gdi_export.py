"""Convert saved case forecasts to the public S2G-DI station contract."""

import numpy as np
import pandas as pd
import xarray as xr


def export_case(predictions, case_data, run):
    required = {'mean', 'sites', 'x_static', 'steps'}
    missing = required - predictions.keys()
    if missing:
        raise ValueError(f'Archive missing fields: {sorted(missing)}')
    sites = np.asarray(predictions['sites']).astype(str)
    source_sites = np.asarray(case_data['sites']).astype(str)
    if sites.ndim != 1 or not sites.size or len(set(sites)) != sites.size:
        raise ValueError('Station IDs must be nonempty and unique')
    if len(set(source_sites)) != source_sites.size or set(sites) != set(source_sites):
        raise ValueError('Station alignment with case dataset failed')
    static = np.asarray(predictions['x_static'])
    lookup = {site: i for i, site in enumerate(source_sites)}
    expected = np.asarray(case_data['x_static'])[[lookup[s] for s in sites]]
    if static.shape != expected.shape or static.ndim != 2 or static.shape[1] < 2:
        raise ValueError('Static row alignment failed')
    if not np.allclose(static, expected, rtol=0, atol=1e-6, equal_nan=True):
        raise ValueError('Static coordinate alignment failed')
    config = run['config']
    key = run['test'].removeprefix('case_')
    starts = config['case_studies'][key]
    indices = np.asarray(case_data['time_index'])
    if (str(np.asarray(case_data['dataset_kind']).item()) != 'case'
            or indices.shape != source_sites.shape
            or len(starts) != 1 or not np.all(indices == 0)):
        raise ValueError('Only a single verified case initialization is supported')
    steps = np.asarray(predictions['steps'])
    if (steps.ndim != 1 or not steps.size or not np.issubdtype(steps.dtype, np.integer)
            or len(set(steps)) != steps.size or np.any(steps < 0)
            or np.any(steps >= config['horizon_len'])
            or not np.array_equal(steps, run['steps'])):
        raise ValueError('Archive steps must be unique, in range, and match saved run steps')
    mean = np.asarray(predictions['mean'])
    if mean.shape != (sites.size, steps.size):
        raise ValueError('Mean shape must be station by steps')
    if np.any(np.isinf(mean)):
        raise ValueError('Mean contains infinite values')
    if np.any(~np.isfinite(mean).any(axis=0)):
        raise ValueError('Each frame needs usable stations')
    lon = static[:, 0] + config['ref_lon']
    lat = static[:, 1] + config['ref_lat']
    if not (np.isfinite(lon).all() and np.isfinite(lat).all()
            and (abs(lon) <= 180).all() and (abs(lat) <= 90).all()):
        raise ValueError('Invalid absolute station coordinates')
    start = pd.Timestamp(starts[0])
    start = start.tz_localize('UTC') if start.tzinfo is None else start.tz_convert('UTC')
    init = (start + pd.Timedelta(minutes=5 * config['lookback_len'])).tz_localize(None)
    order = np.argsort(steps)
    leads = (steps[order] + 1) * 5
    times = init.to_datetime64() + leads * np.timedelta64(1, 'm')
    return xr.Dataset(
        {'i10fg': (('station', 'time'), mean[:, order], {'units': 'm s-1'}),
         'latitude': ('station', lat, {'units': 'degrees_north'}),
         'longitude': ('station', lon, {'units': 'degrees_east'}),
         'lead_minutes': ('time', leads),
         'forecast_reference_time': init.to_datetime64()},
        coords={'station': sites, 'time': times},
        attrs={'source_product': 'TabPFN predictive mean', 'time_zone': 'UTC',
               'negative_input_values': int((mean < 0).sum())})
