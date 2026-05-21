#!/usr/bin/env python3
# -*- coding: utf-8 -*-
'''Generates training and testing data for 2D advection‑diffusion equation.

The parameter‑of‑interest is a discretization of a continuous random field on a
two‑dimensional unit square. The forward model is solved with FEniCS.

Outputs will be stored in the directories designated by the FilePaths class.

Author: Hwan Goh, Oden Institute, Austin, Texas 2020
         (modified for 2D advection‑diffusion)
'''
import os
import sys
sys.path.insert(0, os.path.realpath('../../../src'))
sys.path.insert(0, os.path.realpath('..'))

import numpy as np
import pandas as pd

# Import src code
from utils_io.value_to_string import value_to_string

# Import data generator codes
from filepaths import FilePaths
from prior_io import save_prior, load_prior
from dataset_io import save_parameter, save_state, load_parameter

# Import FEniCS
import dolfin as fe

import pdb #Equivalent of keyboard in MATLAB, just add "pdb.set_trace()"

###############################################################################
#                                   Options                                   #
###############################################################################
class Options:
    #=== IO Options ===%
    construct_and_save_matrices = False   # not used for 2D
    construct_prior = True
    draw_and_save_parameters = True

    #=== Data Type ===#
    advection_diffusion = 1

    #=== Select Train or Test Set ===#
    generate_train_data = True
    generate_test_data = False

    #=== Data Properties ===#
    num_data = 5000
    mesh_dimensions = 450
    parameter_dimensions = 450
    num_obs_points = 10

    #=== Prior (full RBF) ===#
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

    #=== Create output directory ===#
    if not os.path.exists(filepaths.directory_dataset):
        os.makedirs(filepaths.directory_dataset)

    ###############################
    #   Generate and Save Prior   #
    ###############################
    #=== Build 2D mesh (UnitSquareMesh(14,29) → 450 nodes) ===#
    mesh = fe.UnitSquareMesh(14, 29)
    V = fe.FunctionSpace(mesh, 'CG', 1)
    coords = V.tabulate_dof_coordinates()
    n_dofs = coords.shape[0]
    assert n_dofs == options.parameter_dimensions, \
        f"Expected {options.parameter_dimensions} DOFs, got {n_dofs}"

    #=== Construct RBF covariance matrix ===#
    # distance matrix
    diff = coords[:, np.newaxis, :] - coords[np.newaxis, :, :]
    dist = np.linalg.norm(diff, axis=-1)
    # squared exponential kernel
    prior_covariance = options.prior_variance * \
        np.exp(- (dist ** 2) / (2 * options.prior_corr ** 2))
    # Cholesky decomposition
    prior_covariance_cholesky = np.linalg.cholesky(prior_covariance)
    prior_covariance_inverse = np.linalg.inv(prior_covariance)
    prior_covariance_cholesky_inverse = np.linalg.inv(prior_covariance_cholesky)
    prior_mean = options.prior_mean_full * np.ones(options.parameter_dimensions)

    #=== Save prior ===#
    if options.construct_prior and not options.generate_test_data:
        save_prior(filepaths, prior_mean,
                   prior_covariance, prior_covariance_inverse,
                   prior_covariance_cholesky, prior_covariance_cholesky_inverse)

    ##############################
    #   Generate and Save Data   #
    ##############################
    #=== Draw parameters from prior ===#
    if options.draw_and_save_parameters:
        parameter = np.zeros((options.num_data, options.parameter_dimensions))
        for m in range(options.num_data):
            epsilon = np.random.normal(0, 1, options.parameter_dimensions)
            parameter[m, :] = prior_covariance_cholesky @ epsilon + prior_mean
        # save parameter csv (same format as original)
        df_parameter = pd.DataFrame({'parameter': parameter.flatten()})
        df_parameter.to_csv(filepaths.parameter + '.csv', index=False)

    #=== Load parameters (re‑read from csv to match original workflow) ===#
    parameter = load_parameter(filepaths, options.parameter_dimensions, options.num_data)

    #=== Time stepping parameters ===#
    dt = 0.1
    T_final = 0.2   # we only need state at t=0.2
    num_steps = int(T_final / dt)

    #=== FEniCS variational form ===#
    # trial/test functions
    c = fe.TrialFunction(V)
    v = fe.TestFunction(V)
    c_n = fe.Function(V)   # previous time step

    # advection velocity (constant)
    vel = fe.Constant((1.0, 0.5))
    kappa = fe.Constant(0.001)

    # bilinear form (implicit Euler)
    F = (c * v * fe.dx
         - c_n * v * fe.dx
         + dt * fe.dot(vel, fe.grad(c)) * v * fe.dx
         + dt * kappa * fe.dot(fe.grad(c), fe.grad(v)) * fe.dx)
    a, L = fe.lhs(F), fe.rhs(F)

    #=== Pre‑allocate state array ===#
    state = np.zeros((options.num_data, options.mesh_dimensions))

    #=== Loop over each parameter sample ===#
    for m in range(options.num_data):
        # initial condition = parameter field
        c_n.vector()[:] = parameter[m, :]

        # time loop
        for n in range(num_steps):
            # solve linear system
            A = fe.assemble(a)
            b = fe.assemble(L)
            fe.solve(A, c_n.vector(), b)

        # store final state
        state[m, :] = c_n.vector()[:]

    #=== Generate observation indices (random 10 DOFs) ===#
    np.random.seed(options.random_seed)
    obs_indices = np.sort(
        np.random.choice(
            range(options.mesh_dimensions),
            options.num_obs_points,
            replace=False
        )
    )
    state_obs = state[:, obs_indices]

    #=== Save dataset using original IO functions ===#
    save_parameter(filepaths, parameter)
    save_state(filepaths, obs_indices, state, state_obs)

    print('Data Generated and Saved')
