#!/usr/bin/env python3
# -*- coding: utf-8 -*-
'''Generates training and testing data for 2D advection‑diffusion equation.

The parameter-of-interest is the initial concentration field (c0) defined on
a 2D unit‑square mesh.  The forward model solves the advection‑diffusion PDE
for two time steps (dt = 0.1) and returns the concentration at a set of
observation points at the final time t = 0.2.

Outputs are stored in the directories designated by the FilePaths class.

Author: Hwan Goh, Oden Institute, Austin, Texas 2020
'''
import os
import sys
src_path = '/home/jlzhao/uq-vae/codes/src'
if src_path not in sys.path:
    sys.path.insert(0, src_path)

script_dir = '/home/jlzhao/uq-vae/codes/projects/advection_diffusion_2d'
if script_dir not in sys.path:
    sys.path.insert(0, script_dir)

import numpy as np
import dolfin as fe

# Import src code
from utils_io.value_to_string import value_to_string

# Import data generator codes
from filepaths import FilePaths
from prior_io import save_prior, load_prior
from forward_functions import advection_diffusion_2d
from dataset_io import save_parameter, save_state, load_parameter

import pdb #Equivalent of keyboard in MATLAB, just add "pdb.set_trace()"

###############################################################################
#                                   Options                                   #
###############################################################################
class Options:
    #=== IO Options ===%
    construct_prior = True
    draw_and_save_parameters = True

    #=== Data Type ===#
    advection_diffusion = 1

    #=== Select Train or Test Set ===#
    generate_train_data = False
    generate_test_data = True

    #=== Data Properties ===#
    num_data = 5000
    mesh_dimensions = 450
    parameter_dimensions = 450
    num_obs_points = 10

    #=== Full Prior (RBF) ===#
    prior_type_full = True
    prior_mean_full = 2.0
    prior_variance = 2.0
    prior_corr = 0.3

    #=== Plotting ===#
    plot_parameters = False
    plot_states = False

    #=== Random Seed ===#
    random_seed = 4

###############################################################################
#                                  Driver                                     #
###############################################################################
if __name__ == "__main__":
    ##################
    #   Setting Up   #
    ##################
    #=== Run Options ===#
    options = Options()

    #=== File Paths ===#
    filepaths = FilePaths(options)

    ###############################
    #   Generate and Save Prior   #
    ###############################
    #=== Mesh (UnitSquareMesh(14,29) → 15×30 = 450 nodes) ===#
    mesh = fe.UnitSquareMesh(14, 29)
    V = fe.FunctionSpace(mesh, 'CG', 1)
    coords = V.tabulate_dof_coordinates()
    # coords shape (450,2)

    #=== Construct and Save Prior (RBF covariance) ===#
    if options.construct_prior == True and options.generate_test_data == False:
        # Prior mean
        prior_mean = options.prior_mean_full * np.ones(options.parameter_dimensions)

        # Distance matrix
        dist_matrix = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)

        # RBF covariance
        prior_covariance = options.prior_variance * np.exp(-dist_matrix / options.prior_corr)

        # Add small nugget for numerical stability
        prior_covariance += np.finfo(np.float64).eps * np.eye(options.parameter_dimensions)

        prior_covariance_inverse = np.linalg.inv(prior_covariance)
        prior_covariance_cholesky = np.linalg.cholesky(prior_covariance)
        prior_covariance_cholesky_inverse = np.linalg.inv(prior_covariance_cholesky)

        save_prior(filepaths, prior_mean,
                   prior_covariance, prior_covariance_inverse,
                   prior_covariance_cholesky, prior_covariance_cholesky_inverse)

    ##############################
    #   Generate and Save Data   #
    ##############################
    #=== Draw From Prior ===#
    if options.draw_and_save_parameters == 1:
        parameter = np.zeros((options.num_data, options.parameter_dimensions))
        prior_mean, _, _, prior_covariance_cholesky, _ = load_prior(filepaths,
                                                                    options.parameter_dimensions)
        for m in range(0, options.num_data):
            epsilon = np.random.normal(0, 1, options.parameter_dimensions)
            parameter[m, :] = np.matmul(prior_covariance_cholesky, epsilon) + prior_mean.T
        if not os.path.exists(filepaths.directory_dataset):
            os.makedirs(filepaths.directory_dataset)
        import pandas as pd
        df_parameter = pd.DataFrame({'parameter': parameter.flatten()})
        df_parameter.to_csv(filepaths.parameter + '.csv', index=False)

    #=== Load Parameters ===#
    parameter = load_parameter(filepaths, options.parameter_dimensions, options.num_data)

    #=== Generate State (solve PDE) ===#
    state = np.zeros((options.num_data, options.mesh_dimensions))
    dt = 0.1
    num_time_steps = 2  # evolve to t = 0.2

    # Observation indices (same for all samples)
    np.random.seed(options.random_seed)
    obs_indices = np.sort(
        np.random.choice(
            range(0, options.mesh_dimensions), options.num_obs_points, replace=False))

    for m in range(0, options.num_data):
        state_obs = advection_diffusion_2d(parameter[m, :], mesh, V,
                                           dt, num_time_steps, obs_indices)
        state[m, obs_indices] = state_obs

    #=== Save Dataset ====#
    save_parameter(filepaths, parameter)
    save_state(filepaths, obs_indices, state, state)
    print('Data Generated and Saved')
