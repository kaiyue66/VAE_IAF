import os
import sys
import numpy as np
import yaml
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from filepaths import FilePaths
from dataset_io import save_parameter, save_state
from prior_io import save_prior
from forward_functions import (
        forward_model_poisson,
        forward_model_poisson_matrix,
        load_dof_metadata,
        load_fem_operators_poisson_matrix,
)


class Options:
    """从当前选择的 options 文件读取数据生成配置。"""
    def __init__(self):
        config_dir = os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                'config_files')
        # 使用 options_vae.yaml 生成 VAE 数据；使用 options_vaeiaf.yaml 生成 IAF 数据。
        options_file = 'options_vae.yaml'
        # options_file = 'options_vaeiaf.yaml'
        self.options_file = os.path.join(config_dir, options_file)

        with open(self.options_file, 'r') as f:
            opt = yaml.safe_load(f)

        # 手动切换 train/test 数据生成。
        self.generate_train_data = True
        self.generate_test_data = False

        for key, val in opt.items():
            setattr(self, key, val)

        if self.generate_train_data:
            self.num_data = int(self.num_data_train_load)
        else:
            self.num_data = int(self.num_data_test_load)

        self.mesh_dimensions = int(self.parameter_dimensions)


def _get_prior_config(options, split):
    if getattr(options, 'prior_type_AC_' + split, False):
        return {
                'kind': 'AC',
                'mean': float(getattr(options, 'prior_mean_AC_' + split)),
                'variance': float(getattr(options, 'prior_variance_AC_' + split)),
                'corr': float(getattr(options, 'prior_corr_AC_' + split)),
        }

    if getattr(options, 'prior_type_blp_' + split, False):
        return {
                'kind': 'blp',
                'mean': float(getattr(options, 'prior_mean_blp_' + split)),
                'variance': float(getattr(options, 'prior_gamma_blp_' + split)),
                'corr': float(getattr(options, 'prior_delta_blp_' + split)),
        }

    if getattr(options, 'prior_type_matern_' + split, False):
        return {
                'kind': 'matern',
                'mean': 0.0,
                'variance': 1.0,
                'corr': float(getattr(options, 'prior_cov_length_' + split)),
        }

    raise ValueError('No prior type configured for %s split.' % split)


def build_gaussian_prior(coords, options, split):
    """根据指定 split 的 YAML 先验参数构造高斯随机场统计量。"""
    prior_config = _get_prior_config(options, split)
    dist_matrix = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    cov_matrix = prior_config['variance'] * np.exp(
            -dist_matrix**2 / (2.0 * prior_config['corr']**2))
    cov_matrix += 1e-10 * np.eye(coords.shape[0])
    mean_vector = np.full(coords.shape[0], prior_config['mean'], dtype=np.float64)

    L = np.linalg.cholesky(cov_matrix)
    cov_inv = np.linalg.inv(cov_matrix)
    L_inv = np.linalg.inv(L)
    return mean_vector, cov_matrix, cov_inv, L, L_inv


def load_or_create_obs_indices(options, filepaths, coords):
    """训练集固定观测点；测试集必须复用训练集观测点。"""
    obs_indices_path = filepaths.obs_indices + '.csv'
    obs_points_path = filepaths.obs_points

    if options.generate_train_data:
        obs_indices = np.sort(
                np.random.choice(
                        np.arange(coords.shape[0]),
                        int(options.num_obs_points),
                        replace=False))
        np.savetxt(
                obs_indices_path, obs_indices, delimiter=',',
                header='obs_indices', comments='', fmt='%d')
        np.savetxt(obs_points_path, coords[obs_indices, :], delimiter=',')
        return obs_indices

    if not os.path.exists(obs_indices_path):
        raise FileNotFoundError(
                'obs_indices.csv was not found. Generate the training dataset '
                'first so test data uses the same observation indices.')

    obs_indices = np.loadtxt(
            obs_indices_path, delimiter=',', skiprows=1, dtype=int)
    obs_indices = np.asarray(obs_indices, dtype=int).reshape(-1)
    if not os.path.exists(obs_points_path):
        np.savetxt(obs_points_path, coords[obs_indices, :], delimiter=',')
    return obs_indices


def main():
    options = Options()
    use_matrix_forward = True
    filepaths = FilePaths(options)

    np.random.seed(int(options.random_seed))
    coords, boundary_indices = load_dof_metadata(
            filepaths, int(options.parameter_dimensions))
    n_nodes = coords.shape[0]
    if n_nodes != int(options.parameter_dimensions):
        raise ValueError('dof metadata does not match parameter_dimensions.')

    tqdm.write('options_file: %s' % options.options_file)
    tqdm.write('directory_dataset: %s' % filepaths.directory_dataset)
    tqdm.write('forward_mode: %s' % (
            'matrix forward' if use_matrix_forward else 'fenics forward'))
    tqdm.write('num_data=%d, parameter_dimensions=%d, num_obs_points=%d' % (
            options.num_data, n_nodes, int(options.num_obs_points)))

    # 训练端读取 regularization prior；数据采样使用 train/test prior。
    if options.generate_train_data:
        reg_prior = build_gaussian_prior(coords, options, 'reg')
        save_prior(filepaths, *reg_prior)
        mean_m, _, _, sample_L, _ = build_gaussian_prior(
                coords, options, 'train')
    else:
        mean_m, _, _, sample_L, _ = build_gaussian_prior(
                coords, options, 'test')

    obs_indices = load_or_create_obs_indices(options, filepaths, coords)

    all_parameters = np.zeros((options.num_data, n_nodes), dtype=np.float64)
    all_states_full = np.zeros((options.num_data, n_nodes), dtype=np.float64)
    all_states_obs = np.zeros(
            (options.num_data, int(options.num_obs_points)), dtype=np.float64)

    fem_operators = None
    if use_matrix_forward:
        fem_operators = load_fem_operators_poisson_matrix(options, filepaths)

    progress_label = 'train' if options.generate_train_data else 'test'
    for i in tqdm(
            range(options.num_data),
            desc=progress_label,
            total=options.num_data,
            unit='sample',
            dynamic_ncols=True,
            miniters=1,
            mininterval=0):
        z = np.random.randn(n_nodes)
        latent_m = mean_m + sample_L @ z
        all_parameters[i, :] = latent_m

        if use_matrix_forward:
            state_obs, state_full = forward_model_poisson_matrix(
                    options, latent_m, obs_indices, fem_operators)
        else:
            state_obs, state_full = forward_model_poisson(
                    options, latent_m, obs_indices)

        state_full[boundary_indices] = 0.0
        all_states_full[i, :] = state_full
        all_states_obs[i, :] = state_obs

    save_parameter(filepaths, all_parameters)
    save_state(filepaths, obs_indices, all_states_full, all_states_obs)

    tqdm.write('saved parameter: %s.csv' % filepaths.parameter)
    tqdm.write('saved state_obs: %s.csv' % filepaths.state_obs)
    tqdm.write('saved state_full: %s.csv' % filepaths.state_full)
    tqdm.write('Poisson 2D data generation complete.')


if __name__ == '__main__':
    main()
