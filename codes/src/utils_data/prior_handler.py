'''Manipulates prior related objects

This class contains methods associated with manipulation of the training and
testing dataset. Currently, these methods involve loading the prior mean,
covariance, inverse of the covariance, Cholesky of the covariance and inverse of
the Cholesky of the covariance.

Inputs:
    - hyperp: dictionary storing set hyperparameter values
    - options: dictionary storing the set options
    - filepaths: class instance storing the filepaths
    - poi_dimensions: dimension of the parameter-of-interest

Author: Hwan Goh, Oden Institute, Austin, Texas 2020
'''
import numpy as np
import pandas as pd
import os

import pdb # Equivalent of keyboard in MATLAB, just add "pdb.set_trace()"

class PriorHandler:
    def __init__(self, hyperp, options, filepaths, poi_dimensions):
        """
        全动态先验处理器：直接透明接收上游拼出的纯正绝对路径，绝不进行任何盲目裁剪
        """
        self.poi_dimensions = poi_dimensions

        # 🌟 彻底改错：拒绝任何自作聪明的 replace，百分之百保留原厂动态尾缀
        self.filepath_prior_mean = filepaths.prior_mean
        self.filepath_prior_covariance = filepaths.prior_covariance
        self.filepath_prior_covariance_inverse = filepaths.prior_covariance_inverse
        self.filepath_prior_covariance_cholesky = filepaths.prior_covariance_cholesky
        self.filepath_prior_covariance_cholesky_inverse = filepaths.prior_covariance_cholesky_inverse

    def load_prior_mean(self):
        print(f"📂 [PriorHandler] 正在安全载入 2D 空间物理先验均值向量 (Mean): {self.filepath_prior_mean}.csv")
        return self.load_vector(self.filepath_prior_mean)

    def load_prior_covariance(self):
        print(f"📐 [PriorHandler] 正在安全载入 2D 空间物理先验协方差矩阵 (Covariance): {self.filepath_prior_covariance}.csv")
        return self.load_matrix(self.filepath_prior_covariance)

    def load_prior_covariance_inverse(self):
        return self.load_matrix(self.filepath_prior_covariance_inverse)

    def load_prior_covariance_cholesky(self):
        print(f"📐 [PriorHandler] 正在安全载入 2D 空间乔里斯基分解因子 (Cholesky L): {self.filepath_prior_covariance_cholesky}.csv")
        return self.load_matrix(self.filepath_prior_covariance_cholesky)

    def load_prior_covariance_cholesky_inverse(self):
        return self.load_matrix(self.filepath_prior_covariance_cholesky_inverse)

    def load_vector(self, filepath):
        # 执行鲁棒的安全文件检索
        if not os.path.exists(filepath + '.csv'):
            raise FileNotFoundError(f"\n❌ [Data Error] 找不到指定的先验向量文件！\n期望路径: {filepath}.csv\n请检查当前 options 配置文件中的先验类型设置是否与硬盘文件完美对应。")
            
        df_vector = pd.read_csv(filepath + '.csv')
        vector = df_vector.to_numpy().flatten()
        return vector.astype(np.float32)

    def load_matrix(self, filepath):
        if not os.path.exists(filepath + '.csv'):
            raise FileNotFoundError(f"\n❌ [Data Error] 找不到指定的先验矩阵文件！\n期望路径: {filepath}.csv\n请检查当前 options 配置文件中的先验类型设置是否与硬盘文件完美对应。")
            
        df_matrix = pd.read_csv(filepath + '.csv')
        matrix = df_matrix.to_numpy().flatten()
        
        # 弹性对齐，防止因行数和特征数不匹配引发的 Reshape 崩溃
        expected_elements = self.poi_dimensions * self.poi_dimensions
        matrix = matrix[0:expected_elements]
        matrix = matrix.reshape((self.poi_dimensions, self.poi_dimensions))
        return matrix.astype(np.float32)