import numpy as np
import pandas as pd
import os

def save_parameter(filepaths, parameters):
    """Save parameter matrix (num_samples x parameter_dimensions)"""
    df = pd.DataFrame(parameters)
    df.to_csv(filepaths.parameter, index=False, header=False)

def save_state(filepaths, obs_indices, state_obs, state_full):
    """Save observation indices, observation values, and full state values"""
    # Save observation indices
    np.savetxt(filepaths.obs_indices, obs_indices, delimiter=',', fmt='%d')
    # Save observation values (num_samples x num_obs)
    df_obs = pd.DataFrame(state_obs)
    df_obs.to_csv(filepaths.state_obs, index=False, header=False)
    # Save full state values (num_samples x num_obs) – same as state_obs in this case
    df_full = pd.DataFrame(state_full)
    df_full.to_csv(filepaths.state_full, index=False, header=False)
