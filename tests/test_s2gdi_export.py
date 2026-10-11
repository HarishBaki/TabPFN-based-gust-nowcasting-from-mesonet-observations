import numpy as np
import pytest

from gustnow.s2gdi_export import export_case


@pytest.fixture
def case():
    static = np.array([[1., -1., 0., 1., 0., 1.], [2., 1., 0., 1., 0., 1.]])
    data = {'sites': np.array(['A', 'B']), 'x_static': static,
            'time_index': np.array([0, 0]), 'dataset_kind': np.array('case')}
    predictions = {'sites': data['sites'][::-1].copy(), 'x_static': static[::-1].copy(),
                   'mean': np.array([[2., 3.], [4., 5.]], dtype=np.float32), 'steps': np.array([71, 0])}
    run = {'case': 'hybrid', 'test': 'case_example', 'steps': [71, 0],
           'config': {'ref_lon': -75., 'ref_lat': 42., 'lookback_len': 72,
                      'horizon_len': 72, 'case_studies': {'example': ['2023-03-25 18:00']}}}
    return predictions, data, run


def test_offsets_rows_and_partial_leads(case):
    result = export_case(*case)
    assert result.i10fg.dims == ('station', 'time')
    np.testing.assert_array_equal(result.latitude.values, [43., 41.])
    np.testing.assert_array_equal(result.longitude.values, [-73., -74.])
    np.testing.assert_array_equal(result.i10fg.values, [[3., 2.], [5., 4.]])
    np.testing.assert_array_equal(result.lead_minutes.values, [5, 360])
    assert str(result.forecast_reference_time.values).startswith('2023-03-26T00:00')
    assert result.i10fg.attrs['units'] == 'm s-1'


def test_netcdf_roundtrip(case, tmp_path):
    import xarray as xr
    result = export_case(*case)
    result.to_netcdf(tmp_path / 'input.nc')
    with xr.open_dataset(tmp_path / 'input.nc') as recovered:
        np.testing.assert_array_equal(result.i10fg.values, recovered.i10fg.values)
        np.testing.assert_array_equal(result.time.values, recovered.time.values)


@pytest.mark.parametrize('field', ['mean', 'sites', 'x_static', 'steps'])
def test_missing_archive_field_fails(case, field):
    del case[0][field]
    with pytest.raises(ValueError, match='missing'):
        export_case(*case)


def test_duplicate_stations_fail(case):
    case[0]['sites'][:] = 'A'
    with pytest.raises(ValueError, match='unique'):
        export_case(*case)


def test_duplicate_leads_fail(case):
    case[0]['steps'][:] = 0
    with pytest.raises(ValueError, match='steps'):
        export_case(*case)


def test_row_coordinates_must_match(case):
    case[0]['x_static'][0, 0] += 1
    with pytest.raises(ValueError, match='alignment'):
        export_case(*case)


def test_multiple_initializations_are_not_guessed(case):
    case[1]['time_index'][1] = 1
    with pytest.raises(ValueError, match='initialization'):
        export_case(*case)


def test_saved_leads_must_match(case):
    case[2]['steps'] = [0, 71]
    with pytest.raises(ValueError, match='steps'):
        export_case(*case)


def test_all_missing_frame_fails(case):
    case[0]['mean'][:, 0] = np.nan
    with pytest.raises(ValueError, match='usable stations'):
        export_case(*case)


def test_missing_values_and_negative_means_are_not_imputed(case):
    case[0]['mean'][0, 0] = np.nan
    case[0]['mean'][0, 1] = -2.
    result = export_case(*case)
    assert np.isnan(result.i10fg.values[0, 1])
    assert result.i10fg.values[0, 0] == -2.
    assert result.attrs['negative_input_values'] == 1


@pytest.mark.parametrize('value', [np.inf, np.nan, 300.])
def test_invalid_coordinates_fail(case, value):
    case[0]['x_static'][0, 0] = value
    case[1]['x_static'][1, 0] = value
    with pytest.raises(ValueError):
        export_case(*case)


def test_infinite_predictions_fail(case):
    case[0]['mean'][0, 0] = np.inf
    with pytest.raises(ValueError, match='infinite'):
        export_case(*case)
