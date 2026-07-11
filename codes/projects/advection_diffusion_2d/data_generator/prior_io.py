'''Handles saving and loading of Gaussian random field prior statistical matrices

Author: Hwan Goh, Oden Institute, Austin, Texas 2020
Reviewed and Aligned for 2D Advection-Diffusion 2026
'''
import numpy as np
import pandas as pd

def save_prior(filepaths, prior_mean,
               prior_covariance, prior_covariance_inverse,
               prior_covariance_cholesky, prior_covariance_cholesky_inverse):
    """保存构造好的高斯随机场先验统计特征矩阵（平铺为 CSV 单列）"""

    #=== Mean ===#
    df_prior_mean = pd.DataFrame({'prior_mean': prior_mean.flatten()})
    df_prior_mean.to_csv(filepaths.prior_mean + '.csv', index=False)

    #=== Covariance ===#
    df_prior_covariance = pd.DataFrame({'prior_covariance': prior_covariance.flatten()})
    df_prior_covariance.to_csv(filepaths.prior_covariance + '.csv', index=False)

    #=== Covariance Inverse ===#
    df_prior_covariance_inverse = pd.DataFrame(
            {'prior_covariance_inverse': prior_covariance_inverse.flatten()})
    df_prior_covariance_inverse.to_csv(filepaths.prior_covariance_inverse + '.csv', index=False)

    #=== Covariance Cholesky ===#
    df_prior_covariance_cholesky = pd.DataFrame(
            {'prior_covariance_cholesky': prior_covariance_cholesky.flatten()})
    df_prior_covariance_cholesky.to_csv(
            filepaths.prior_covariance_cholesky + '.csv', index=False)

    #=== Covariance Cholesky Inverse ===#
    df_prior_covariance_cholesky_inverse = pd.DataFrame(
            {'prior_covariance_cholesky_inverse': prior_covariance_cholesky_inverse.flatten()})
    df_prior_covariance_cholesky_inverse.to_csv(
            filepaths.prior_covariance_cholesky_inverse + '.csv', index=False)


def load_prior(filepaths, dimensions):
    """从 CSV 文件中读取先验矩阵并精确恢复 2D 空间维度，自动转为精度合规的 float32"""

    #=== Mean ===#
    df_prior_mean = pd.read_csv(filepaths.prior_mean + '.csv')
    prior_mean = df_prior_mean.to_numpy().astype(np.float32)

    #=== Covariance ===#
    df_prior_covariance = pd.read_csv(filepaths.prior_covariance + '.csv')
    prior_covariance = df_prior_covariance.to_numpy().reshape((dimensions, dimensions)).astype(np.float32)

    #=== Covariance Inverse ===#
    df_prior_covariance_inverse = pd.read_csv(filepaths.prior_covariance_inverse + '.csv')
    prior_covariance_inverse = df_prior_covariance_inverse.to_numpy().reshape((dimensions, dimensions)).astype(np.float32)

    #=== Covariance Cholesky ===#
    df_prior_covariance_cholesky = pd.read_csv(filepaths.prior_covariance_cholesky + '.csv')
    prior_covariance_cholesky = df_prior_covariance_cholesky.to_numpy().reshape((dimensions, dimensions)).astype(np.float32)

    #=== Covariance Cholesky Inverse ===#
    df_covariance_cholesky_inverse = pd.read_csv(filepaths.prior_covariance_cholesky_inverse + '.csv')
    prior_covariance_cholesky_inverse = df_covariance_cholesky_inverse.to_numpy().reshape((dimensions, dimensions)).astype(np.float32)

    return prior_mean, prior_covariance, prior_covariance_inverse,\
            prior_covariance_cholesky, prior_covariance_cholesky_inverse