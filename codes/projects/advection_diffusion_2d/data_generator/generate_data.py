import numpy as np
import yaml
import os
import sys
from tqdm import tqdm

try:
    import dolfin as fe
except Exception as exc:
    raise RuntimeError(
            "Failed to import dolfin. Run data generation in the FEniCS "
            "environment, for example: conda run -n fenics_legacy python "
            "/home/jlzhao/uq-vae/codes/projects/advection_diffusion_2d/"
            "data_generator/generate_data.py") from exc

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from filepaths import FilePaths
from forward_functions import (
        forward_model,
        forward_model_matrix,
        get_velocity,
        load_fem_operators_matrix,
)
from dataset_io import save_parameter, save_state
from prior_io import save_prior, load_prior

class Options:
    """Configuration loaded from the selected dataset-generation YAML file."""
    def __init__(self):
        config_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'config_files')
        #=== Manual Options File Switch ===#
        # Use options_vae.yaml when generating data for VAE.
        # Use options_vaeiaf.yaml when generating data for IAF.
        # Do not read hyperparameters_*.yaml here: those files control training,
        # not dataset generation.
        options_file = 'options_vae.yaml'
        # options_file = 'options_vaeiaf.yaml'
        options_path = os.path.join(config_dir, options_file)
        self.options_file = options_path

        with open(options_path, 'r') as f:
            opt = yaml.safe_load(f)

        # 2D continuous-space project flag.
        self.advection_diffusion = 1

        #=== Manual Dataset Split Switch ===#
        # To generate training data:
        #     self.generate_train_data = True
        #     self.generate_test_data = False
        # To generate testing data:
        #     self.generate_train_data = False
        #     self.generate_test_data = True
        self.generate_train_data = False
        self.generate_test_data = True

        if self.generate_train_data:
            self.num_data = opt.get('num_data_train_load', 1000)
        else:
            self.num_data = opt.get('num_data_test_load', 200)

        # Spatial and observation dimensions.
        self.parameter_dimensions = opt.get('parameter_dimensions', 450)
        self.mesh_dimensions = self.parameter_dimensions
        self.num_obs_points = opt.get('num_obs_points', 10)

        # Expose all YAML entries as attributes for downstream filepath helpers.
        for key, val in opt.items():
            setattr(self, key, val)


def main():
    options = Options()
    use_matrix_forward = True
    filepaths = FilePaths(options)
    tqdm.write('options_file: %s'%(options.options_file))

    fe.set_log_level(fe.LogLevel.ERROR)
    np.random.seed(options.random_seed)

    # 1. Build the same mesh/dof ordering used by the saved FEM matrices.
    mesh = fe.UnitSquareMesh(14, 29)
    V = fe.FunctionSpace(mesh, 'CG', 1)
    coords = V.tabulate_dof_coordinates().reshape((-1, 2))
    n_nodes = coords.shape[0]
    assert n_nodes == options.parameter_dimensions, f"网格节点数 ({n_nodes}) 与 VAE 维度定义不匹配！"

    def boundary_marker(x, on_boundary):
        return on_boundary

    bc = fe.DirichletBC(V, fe.Constant(0.0), boundary_marker)
    boundary_indices = np.array(
            sorted(bc.get_boundary_values().keys()), dtype=int)

    # =========================================================================
    # Stage 1: Gaussian random-field prior.
    # =========================================================================
    if options.generate_test_data is False:
        tqdm.write("[Train Mode] Building prior covariance from YAML settings...")
        dist_matrix = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)

        variance = getattr(options, 'prior_variance_ac_train', 2.0)
        l = getattr(options, 'prior_corr_ac_train', 0.3)
        mean_val = getattr(options, 'prior_mean_ac_train', 2.0)

        cov_matrix = variance * np.exp(-dist_matrix**2 / (2 * l**2))
        cov_matrix += 1e-10 * np.eye(n_nodes)

        mean_vector = np.full(n_nodes, mean_val)
        mean_vector[boundary_indices] = 0.0
        cov_matrix[boundary_indices, :] = 0.0
        cov_matrix[:, boundary_indices] = 0.0
        cov_matrix[boundary_indices, boundary_indices] = 1e-10

        L = np.linalg.cholesky(cov_matrix)
        cov_inv = np.linalg.inv(cov_matrix)
        L_inv = np.linalg.inv(L)

        save_prior(filepaths, mean_vector, cov_matrix, cov_inv, L, L_inv)
    else:
        tqdm.write("[Test Mode] Loading the prior saved by the training dataset run...")
        mean_vector, _, _, L, _ = load_prior(filepaths, options.parameter_dimensions)
        mean_vector = mean_vector.flatten()

    # =========================================================================
    # Stage 2: Observation node indices.
    # =========================================================================
    obs_indices_path = filepaths.obs_indices + '.csv'
    obs_points_path = os.path.join(filepaths.directory_dataset, 'obs_points.csv')

    if options.generate_test_data is False:
        obs_indices = np.sort(
                np.random.choice(range(0, n_nodes),
                                 options.num_obs_points,
                                 replace=False))
        obs_points = coords[obs_indices, :]
        np.savetxt(obs_indices_path, obs_indices, delimiter=',', header='obs_indices', comments='')
        np.savetxt(obs_points_path, obs_points, delimiter=',')
    else:
        if os.path.exists(obs_indices_path):
            tqdm.write("Loaded observation indices from the training dataset run.")
            obs_indices = np.loadtxt(obs_indices_path, delimiter=',', skiprows=1, dtype=int)
            obs_indices = np.asarray(obs_indices, dtype=int).flatten()
            obs_points = coords[obs_indices, :]
            if not os.path.exists(obs_points_path):
                np.savetxt(obs_points_path, obs_points, delimiter=',')
        else:
            raise FileNotFoundError(
                    "obs_indices.csv was not found for test data generation. "
                    "Generate the training dataset first so test data uses the "
                    "same observation indices.")

    # =========================================================================
    # Stage 3: Allocate dataset arrays.
    # =========================================================================
    obs_dimensions = options.num_obs_points * options.num_time_steps
    all_parameters = np.zeros((options.num_data, n_nodes))
    all_states_obs = np.zeros((options.num_data, obs_dimensions))
    all_states_full = np.zeros((options.num_data, n_nodes))
    all_jacs_obs = np.zeros((options.num_data, options.num_obs_points, n_nodes))

    dt = getattr(options, 'time_dt', 0.1)
    kappa = getattr(options, 'kappa', 0.001)
    velocity_value = get_velocity(options)
    forward_mode = 'matrix forward' if use_matrix_forward else 'fenics forward'
    tqdm.write('forward_mode: %s'%(forward_mode))
    tqdm.write(
            'PDE parameters: time_dt=%s, kappa=%s, velocity=%s, '
            'num_time_steps=%s, num_obs_points=%s'%(
                    dt, kappa, velocity_value,
                    options.num_time_steps, options.num_obs_points))
    forward_model._printed_pde_parameters = True

    fem_operators = None
    if use_matrix_forward:
        fem_operators = load_fem_operators_matrix(
                options, filepaths.directory_dataset)
        fem_operators['boundary_indices'] = boundary_indices

    tqdm.write(f"Forward solver ready: {forward_mode}")
    tqdm.write(f"Generating {options.num_data} samples...")

    progress_label = 'train' if options.generate_train_data else 'test'

    # Stage 4: Forward propagation and Jacobian output.
    for i in tqdm(
            range(options.num_data),
            desc=progress_label,
            total=options.num_data,
            unit='sample',
            dynamic_ncols=True,
            miniters=1,
            mininterval=0):
        z = np.random.randn(n_nodes)
        parameter = mean_vector + L @ z
        parameter[boundary_indices] = 0.0
        all_parameters[i, :] = parameter

        # Compute full state, observation time series, and final-time Jacobian.
        if use_matrix_forward:
            state_obs, state_full, Jac_obs, Jac_full = forward_model_matrix(
                    options, parameter, obs_indices, fem_operators)
        else:
            state_obs, state_full, Jac_obs, Jac_full = forward_model(
                    options, parameter, obs_indices)

        all_states_obs[i, :] = state_obs
        all_states_full[i, :] = state_full
        all_jacs_obs[i, :, :] = Jac_obs

    # =========================================================================
    # Stage 5: Save generated arrays.
    # =========================================================================
    tqdm.write("Saving generated 2D physics data...")
    save_parameter(filepaths, all_parameters)

    save_state(filepaths, obs_indices, all_states_full, all_states_obs)

    npy_save_path = os.path.join(os.path.dirname(filepaths.parameter), 'all_jacs_obs.npy')
    np.save(npy_save_path, all_jacs_obs)
    tqdm.write(f"Saved observation Jacobian array: {npy_save_path}")

    tqdm.write("Data generation complete.")


if __name__ == '__main__':
    main()
