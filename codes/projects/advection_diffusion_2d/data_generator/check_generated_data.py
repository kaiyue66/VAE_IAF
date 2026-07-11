"""Check generated advection_diffusion_2d dataset files.

This script is read-only. It validates generated state/parameter/Jacobian data
and lightly exercises the training data-loading path without modifying src or
utils_project.
"""
import glob
import os
import re
import sys

import numpy as np
import pandas as pd
import yaml


PROJECT_DIR = '/home/jlzhao/uq-vae/codes/projects/advection_diffusion_2d'
SRC_DIR = '/home/jlzhao/uq-vae/codes/src'
DATASET_ROOT = '/home/jlzhao/uq-vae/datasets/advection_diffusion_2d'
DATASET_DIR = os.path.join(
        DATASET_ROOT, 'advection_diffusion_2d', 'm450_n450')

sys.path.insert(0, PROJECT_DIR)
sys.path.insert(0, SRC_DIR)


class AttrDict(dict):
    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError:
            raise AttributeError(key)

    def __setattr__(self, key, value):
        self[key] = value


def _load_yaml(path):
    with open(path, 'r') as f:
        return yaml.safe_load(f)


def _load_csv_vector(path):
    return pd.read_csv(path).to_numpy().reshape(-1)


def _parse_num_data(path):
    match = re.search(r'_d(\d+)_', os.path.basename(path))
    return int(match.group(1)) if match else None


def _latest(paths):
    return max(paths, key=os.path.getmtime) if paths else None


def _rel_diff(a, b):
    denom = max(np.linalg.norm(a), np.linalg.norm(b), 1e-30)
    return np.linalg.norm(a - b) / denom


def _check_finite(name, array):
    finite = bool(np.isfinite(array).all())
    nan_count = int(np.isnan(array).sum())
    inf_count = int(np.isinf(array).sum())
    return {
            'name': name,
            'finite': finite,
            'nan_count': nan_count,
            'inf_count': inf_count,
    }


def _load_state_obs_file(path, num_obs_points, num_time_steps):
    raw = _load_csv_vector(path)
    expected_width = num_obs_points * num_time_steps
    num_data = _parse_num_data(path)
    if num_data is None:
        num_data = raw.size // expected_width
    return raw.reshape((num_data, expected_width))


def _load_parameter_file(path, parameter_dimensions):
    raw = _load_csv_vector(path)
    num_data = _parse_num_data(path)
    if num_data is None:
        num_data = raw.size // parameter_dimensions
    return raw.reshape((num_data, parameter_dimensions))


def _load_state_full_file(path, parameter_dimensions):
    return _load_parameter_file(path, parameter_dimensions)


def _status_line(ok):
    return 'PASS' if ok else 'FAIL'


def main():
    options = AttrDict(_load_yaml(
            os.path.join(PROJECT_DIR, 'config_files/options_vae.yaml')))
    hyperp = AttrDict(_load_yaml(
            os.path.join(PROJECT_DIR, 'config_files/hyperparameters_vae.yaml')))

    num_obs_points = int(options.num_obs_points)
    num_time_steps = int(options.num_time_steps)
    parameter_dimensions = int(options.parameter_dimensions)
    expected_state_width = num_obs_points * num_time_steps
    expected_jac_tail = (num_obs_points, parameter_dimensions)

    report = []
    failures = []

    all_states_obs_npy = os.path.join(DATASET_DIR, 'all_states_obs.npy')
    if os.path.exists(all_states_obs_npy):
        states_obs_npy = np.load(all_states_obs_npy)
        report.append(('all_states_obs.npy shape', states_obs_npy.shape))
        ok = states_obs_npy.ndim == 2 and states_obs_npy.shape[1] == expected_state_width
        if not ok:
            failures.append('all_states_obs.npy shape mismatch')
        finite_info = _check_finite('all_states_obs.npy', states_obs_npy)
    else:
        states_obs_npy = None
        report.append(('all_states_obs.npy', 'missing; checking state_obs CSV files instead'))
        finite_info = None

    state_obs_train_path = _latest(glob.glob(os.path.join(
            DATASET_DIR, 'advection_diffusion_2d_state_obs_train_o*_d*_m450_n450_*.csv')))
    state_obs_test_path = _latest(glob.glob(os.path.join(
            DATASET_DIR, 'advection_diffusion_2d_state_obs_test_o*_d*_m450_n450_*.csv')))
    parameter_train_path = _latest(glob.glob(os.path.join(
            DATASET_DIR, 'advection_diffusion_2d_parameter_train_d*_m450_n450_*.csv')))
    state_full_train_path = _latest(glob.glob(os.path.join(
            DATASET_DIR, 'advection_diffusion_2d_state_full_train_d*_m450_n450_*.csv')))

    if state_obs_train_path is None:
        failures.append('state_obs train CSV missing')
        state_obs_train = None
    else:
        state_obs_train = _load_state_obs_file(
                state_obs_train_path, num_obs_points, num_time_steps)
        report.append(('state_obs_train CSV path', state_obs_train_path))
        report.append(('state_obs_train shape', state_obs_train.shape))
        if state_obs_train.shape[1] != expected_state_width:
            failures.append('state_obs_train shape mismatch')
        info = _check_finite('state_obs_train', state_obs_train)
        report.append(('state_obs_train finite', info))
        if not info['finite']:
            failures.append('state_obs_train has nan or inf')

    if state_obs_test_path is not None:
        state_obs_test = _load_state_obs_file(
                state_obs_test_path, num_obs_points, num_time_steps)
        report.append(('state_obs_test CSV path', state_obs_test_path))
        report.append(('state_obs_test shape', state_obs_test.shape))
        info = _check_finite('state_obs_test', state_obs_test)
        report.append(('state_obs_test finite', info))
        if state_obs_test.shape[1] != expected_state_width:
            failures.append('state_obs_test shape mismatch')
        if not info['finite']:
            failures.append('state_obs_test has nan or inf')

    if states_obs_npy is not None:
        report.append(('all_states_obs.npy finite', finite_info))
        if not finite_info['finite']:
            failures.append('all_states_obs.npy has nan or inf')

    if state_obs_train is not None and state_obs_train.shape[0] >= 2:
        diff = float(np.max(np.abs(state_obs_train[0] - state_obs_train[1])))
        rel = float(_rel_diff(state_obs_train[0], state_obs_train[1]))
        report.append(('state_obs sample0_sample1 max_abs_diff', diff))
        report.append(('state_obs sample0_sample1 relative_diff', rel))
        if diff == 0.0:
            failures.append('state_obs sample 0 and 1 are identical')
    else:
        failures.append('not enough state_obs samples to compare sample 0 and 1')

    all_jacs_path = os.path.join(DATASET_DIR, 'all_jacs_obs.npy')
    if os.path.exists(all_jacs_path):
        all_jacs = np.load(all_jacs_path)
        report.append(('all_jacs_obs.npy shape', all_jacs.shape))
        ok = all_jacs.ndim == 3 and all_jacs.shape[1:] == expected_jac_tail
        if not ok:
            failures.append('all_jacs_obs.npy shape mismatch')
        info = _check_finite('all_jacs_obs.npy', all_jacs)
        report.append(('all_jacs_obs.npy finite', info))
        if not info['finite']:
            failures.append('all_jacs_obs.npy has nan or inf')
        if all_jacs.shape[0] not in (0,):
            report.append(('all_jacs_obs.npy num_data_note',
                           'single shared filename; may reflect the last generated split'))
    else:
        all_jacs = None
        failures.append('all_jacs_obs.npy missing')

    if parameter_train_path is None:
        failures.append('parameter train CSV missing')
        parameters_train = None
    else:
        parameters_train = _load_parameter_file(parameter_train_path, parameter_dimensions)
        report.append(('parameter_train CSV path', parameter_train_path))
        report.append(('parameter_train shape', parameters_train.shape))
        if parameters_train.shape[1] != parameter_dimensions:
            failures.append('parameter_train shape mismatch')
        info = _check_finite('parameter_train', parameters_train)
        report.append(('parameter_train finite', info))
        if not info['finite']:
            failures.append('parameter_train has nan or inf')

    if state_full_train_path is None:
        report.append(('boundary state check',
                       'unable to check boundary nodes from all_states_obs.npy/state_obs only; '
                       'state_full train CSV not found'))
    else:
        state_full_train = _load_state_full_file(state_full_train_path, parameter_dimensions)
        # Boundary dofs are fixed by generate_data.py for the current mesh. Avoid importing
        # dolfin here; infer fixed boundary nodes from parameter data, then verify state_full.
        if parameters_train is not None:
            boundary_candidates = np.where(np.max(np.abs(parameters_train), axis=0) == 0.0)[0]
            boundary_state_max = float(np.max(np.abs(state_full_train[:, boundary_candidates])))
            report.append(('state_full_train shape', state_full_train.shape))
            report.append(('inferred fixed-boundary node count', int(boundary_candidates.size)))
            report.append(('state_full boundary max_abs', boundary_state_max))
            if boundary_state_max > 1e-8:
                failures.append('state_full boundary nodes are not close to zero')

    dataloader_ok = False
    batch_shapes = {}
    try:
        from utils_io.filepaths_vae import FilePathsTraining
        from utils_project.filepaths_project import FilePathsProject
        from utils_project.construct_data_dict import construct_data_dict
        from utils_training.form_train_val_test import form_train_val_test_tf_batches

        options_for_loader = AttrDict(dict(options))
        options_for_loader.model_aware = False
        options_for_loader.model_augmented = True
        options_for_loader.posterior_diagonal_covariance = True
        options_for_loader.num_data_test = getattr(options_for_loader, 'num_data_test_load', 200)
        hyperp_for_loader = AttrDict(dict(hyperp))

        project_paths = FilePathsProject(options_for_loader)
        filepaths = FilePathsTraining(hyperp_for_loader, options_for_loader, project_paths)
        data_dict = construct_data_dict(hyperp_for_loader, options_for_loader, filepaths)

        train_batches, _, _, _, _, _ = form_train_val_test_tf_batches(
                data_dict['state_obs_train'],
                data_dict['parameter_train'],
                data_dict['state_obs_test'],
                data_dict['parameter_test'],
                hyperp_for_loader.batch_size,
                options_for_loader.random_seed)
        first_batch = next(iter(train_batches))
        state_batch, parameter_batch = first_batch
        batch_shapes['state_batch'] = tuple(state_batch.shape)
        batch_shapes['parameter_batch'] = tuple(parameter_batch.shape)
        if all_jacs is not None:
            batch_shapes['jacobian_array'] = tuple(all_jacs.shape)
        dataloader_ok = True
    except Exception as exc:
        failures.append('dataloader failed: %s: %s'%(type(exc).__name__, exc))
        batch_shapes['error'] = '%s: %s'%(type(exc).__name__, exc)

    report.append(('dataloader_ok', dataloader_ok))
    report.append(('batch_shapes', batch_shapes))

    overall_ok = len(failures) == 0
    print('Generated Data Check Report')
    print('Dataset directory:', DATASET_DIR)
    print('Overall:', _status_line(overall_ok))
    print()
    for key, value in report:
        print('%s: %s'%(key, value))
    if failures:
        print()
        print('Failures:')
        for failure in failures:
            print('- %s'%failure)
    return 0 if overall_ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
