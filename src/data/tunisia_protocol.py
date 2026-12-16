"""Shared, target-date-disjoint protocol for all Tunisia experiments."""
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CUBE = ROOT / 'data/processed/tunisia/tunisia_fire_weather_cube_era5_025.nc'
FEATURES = ('prev_fire_mask', 'temperature_mean_c', 'temperature_max_c',
    'temperature_min_c', 'relative_humidity_mean_pct', 'wind_u_mean_mps',
    'wind_v_mean_mps', 'wind_speed_mean_mps', 'wind_speed_max_mps',
    'precipitation_sum_mm', 'elevation_m', 'coarse_slope_degrees',
    'tree_cover_fraction', 'shrubland_fraction', 'grassland_fraction',
    'cropland_fraction', 'built_up_fraction', 'bare_sparse_fraction',
    'water_fraction', 'wetland_fraction')
PERIODS = {'train': ('2019-01-01', '2022-12-31'),
    'calibration': ('2023-01-01', '2023-06-30'),
    'selection': ('2023-07-01', '2023-12-31'),
    'test': ('2024-01-01', '2025-12-31')}

def arrays(cube):
    shape = cube.prev_fire_mask.shape
    return np.stack([np.broadcast_to(cube[n].values, shape) for n in FEATURES], -1).astype('float32')

def indices(cube, name, sequence_length=1):
    """Both source and target must be inside a split; history may precede it."""
    dates = cube.valid_time.values.astype('datetime64[D]')
    start, end = map(np.datetime64, PERIODS[name])
    return np.flatnonzero((dates >= start) & (dates + np.timedelta64(1, 'D') <= end)
        & cube.target_is_available.values.astype(bool) & (np.arange(len(dates)) >= sequence_length - 1))

def fit_scaler(x, cube):
    ix = indices(cube, 'train')
    values = x[ix, ..., 1:][:, cube.is_tunisia_cell.values.astype(bool)]
    return values.mean((0, 1)), np.maximum(values.std((0, 1)), 1e-6)

def scale(x, mean, std):
    x = x.copy()
    x[..., 1:] = (x[..., 1:] - mean) / std
    return x

def sequences(x, ix, length):
    return np.stack([x[i-length+1:i+1] for i in ix])


def save_network(model, stem):
    """Portable architecture + weights, avoiding HDF5 file-locking on sync drives."""
    from pathlib import Path
    import json
    config=json.loads(model.to_json());config.pop('compile_config',None)
    Path(str(stem)+'.json').write_text(json.dumps(config),encoding='utf-8')
    np.savez_compressed(str(stem)+'.weights.npz',*model.get_weights())

def load_network(stem):
    import tensorflow as tf
    from pathlib import Path
    import json
    config=json.loads(Path(str(stem)+'.json').read_text(encoding='utf-8'));config.pop('compile_config',None)
    model=tf.keras.models.model_from_json(json.dumps(config))
    with np.load(str(stem)+'.weights.npz') as weights:
        model.set_weights([weights[f'arr_{i}'] for i in range(len(weights.files))])
    return model
