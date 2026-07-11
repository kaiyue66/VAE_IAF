"""保存和读取 Poisson 2D 数据生成使用的先验矩阵。"""
import numpy as np
import pandas as pd


def save_prior(filepaths, prior_mean,
               prior_covariance, prior_covariance_inverse,
               prior_covariance_cholesky, prior_covariance_cholesky_inverse):
    """将先验统计量按训练端约定保存为单列 CSV。"""
    pd.DataFrame({'prior_mean': prior_mean.flatten()}).to_csv(
            filepaths.prior_mean + '.csv', index=False)
    pd.DataFrame({'prior_covariance': prior_covariance.flatten()}).to_csv(
            filepaths.prior_covariance + '.csv', index=False)
    pd.DataFrame({'prior_covariance_inverse': prior_covariance_inverse.flatten()}).to_csv(
            filepaths.prior_covariance_inverse + '.csv', index=False)
    pd.DataFrame({'prior_covariance_cholesky': prior_covariance_cholesky.flatten()}).to_csv(
            filepaths.prior_covariance_cholesky + '.csv', index=False)
    pd.DataFrame(
            {'prior_covariance_cholesky_inverse':
             prior_covariance_cholesky_inverse.flatten()}).to_csv(
                    filepaths.prior_covariance_cholesky_inverse + '.csv',
                    index=False)


def load_prior(filepaths, dimensions):
    """从 CSV 恢复先验均值、协方差及其分解矩阵。"""
    prior_mean = pd.read_csv(filepaths.prior_mean + '.csv').to_numpy().flatten()
    prior_covariance = pd.read_csv(
            filepaths.prior_covariance + '.csv').to_numpy().reshape(
                    (dimensions, dimensions))
    prior_covariance_inverse = pd.read_csv(
            filepaths.prior_covariance_inverse + '.csv').to_numpy().reshape(
                    (dimensions, dimensions))
    prior_covariance_cholesky = pd.read_csv(
            filepaths.prior_covariance_cholesky + '.csv').to_numpy().reshape(
                    (dimensions, dimensions))
    prior_covariance_cholesky_inverse = pd.read_csv(
            filepaths.prior_covariance_cholesky_inverse + '.csv').to_numpy().reshape(
                    (dimensions, dimensions))

    return (prior_mean.astype(np.float64),
            prior_covariance.astype(np.float64),
            prior_covariance_inverse.astype(np.float64),
            prior_covariance_cholesky.astype(np.float64),
            prior_covariance_cholesky_inverse.astype(np.float64))
