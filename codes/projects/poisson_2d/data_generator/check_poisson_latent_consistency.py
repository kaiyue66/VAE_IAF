"""验证 Poisson 2D latent m 到正扩散系数 a 的一致性。"""
import os
import sys
import yaml
import numpy as np
import pandas as pd
from scipy.sparse import linalg as sparse_linalg

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from filepaths import FilePaths
from forward_functions import (
        assemble_stiffness_from_prematrix,
        forward_model_poisson,
        forward_model_poisson_matrix,
        latent_to_diffusion,
        load_fem_operators_poisson_matrix,
)


class Options:
    """从当前 options 文件读取检查配置。"""
    def __init__(self):
        config_dir = os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                'config_files')
        options_file = 'options_vae.yaml'
        # options_file = 'options_vaeiaf.yaml'
        self.options_file = os.path.join(config_dir, options_file)
        with open(self.options_file, 'r') as f:
            opt = yaml.safe_load(f)
        for key, val in opt.items():
            setattr(self, key, val)
        self.generate_train_data = True
        self.generate_test_data = False
        self.num_data = int(self.num_data_train_load)


def relative_error(x, y):
    """计算相对误差。"""
    return np.linalg.norm(x - y) / max(np.linalg.norm(y), 1e-300)


def main():
    options = Options()
    filepaths = FilePaths(options)
    n_nodes = int(options.parameter_dimensions)
    epsilon = float(getattr(options, 'epsilon', 1e-6))

    fem_operators = load_fem_operators_poisson_matrix(options, filepaths)
    parameters = pd.read_csv(filepaths.parameter_train + '.csv').to_numpy()
    parameters = parameters.reshape((-1, n_nodes))
    obs_indices = pd.read_csv(filepaths.obs_indices + '.csv').to_numpy()
    obs_indices = obs_indices.astype(int).reshape(-1)

    num_checks = min(3, parameters.shape[0])
    print('options_file: %s' % options.options_file)
    print('epsilon: %.16e' % epsilon)

    for sample_index in range(num_checks):
        latent_m = parameters[sample_index]
        diffusion = latent_to_diffusion(latent_m, options)
        stiffness = assemble_stiffness_from_prematrix(
                latent_m, fem_operators, n_nodes, options)
        system_matrix = stiffness + fem_operators['boundary_matrix']
        lambda_min = sparse_linalg.eigsh(
                system_matrix, k=1, which='SA',
                return_eigenvectors=False, tol=1e-8)[0]

        state_obs_matrix, state_full_matrix = forward_model_poisson_matrix(
                options, latent_m, obs_indices, fem_operators)

        print('sample_index: %d' % sample_index)
        print('latent_m min/max/mean/std: %.16e %.16e %.16e %.16e' % (
                np.min(latent_m), np.max(latent_m),
                np.mean(latent_m), np.std(latent_m)))
        print('a min/max: %.16e %.16e' % (
                np.min(diffusion), np.max(diffusion)))
        print('a positive: %s' % bool(np.all(diffusion > 0.0)))
        print('min(a) > epsilon: %s' % bool(np.min(diffusion) > epsilon))
        print('SPD eigenvalue min: %.16e' % lambda_min)

        try:
            state_obs_fem, state_full_fem = forward_model_poisson(
                    options, latent_m, obs_indices)
            print('state_full FEM vs matrix relative error: %.16e' % (
                    relative_error(state_full_fem, state_full_matrix)))
            print('state_full FEM vs matrix max abs error: %.16e' % (
                    np.max(np.abs(state_full_fem - state_full_matrix))))
            print('state_obs FEM vs matrix relative error: %.16e' % (
                    relative_error(state_obs_fem, state_obs_matrix)))
            print('state_obs FEM vs matrix max abs error: %.16e' % (
                    np.max(np.abs(state_obs_fem - state_obs_matrix))))
        except Exception as exc:
            print('FEM forward vs matrix: NOT RUN (%s)' % exc)


if __name__ == '__main__':
    main()
