'''Manipulates dataset related objects

This class contains methods associated with manipulation of the training and
testing dataset. Methods include:
    1) loading the training and testing dataset
    2) adding noise to the training/testing dataset
    3) form the noise regularization matrix
    4) construct the measurement matrix for the case where
       the parameter-to-observable map is linear
    5) normalizing the data

Inputs:
    - hyperp: dictionary storing set hyperparameter values
    - options: dictionary storing the set options
    - filepaths: class instance storing the filepaths
    - obs_indices: array storing the indices of the observation points
    - poi_dimensions: dimension of the parameter-of-interest
    - qoi_dimensions: dimension of the quantity-of-interest
    - state_dimensions: dimension of the state before measurement has occurred

Author: Hwan Goh, Oden Institute, Austin, Texas 2020
'''

import time
import numpy as np
import pandas as pd
import os

import pdb # Equivalent of keyboard in MATLAB, just add "pdb.set_trace()"

class DataHandler:
    def __init__(self, hyperp, options, filepaths, *args):
        """
        全动态数据处理器：100% 信任并读取上游根据 YAML 动态拼装出的原生路径
        """
        #=== 1. 位置参数变长解包，安全兼容 5 参数与 7 参数调用 ===#
        if len(args) == 3:
            self.poi_dimensions = args[0]
            self.qoi_dimensions = args[1]
            self.state_dimensions = args[2]
            self.obs_indices = np.arange(options.num_obs_points) if hasattr(options, 'num_obs_points') else np.arange(10)
        elif len(args) >= 4:
            self.obs_indices = args[0]
            self.poi_dimensions = args[1]
            self.qoi_dimensions = args[2]
            self.state_dimensions = args[3]
        else:
            self.poi_dimensions = getattr(options, 'parameter_dimensions', 450)
            self.qoi_dimensions = getattr(options, 'num_obs_points', 10)
            self.state_dimensions = getattr(options, 'parameter_dimensions', 450)
            self.obs_indices = np.arange(self.qoi_dimensions)

        #=== 2. 🚀 关键修正：彻底删掉 purify_2d_path！直接、无条件接收原生绝对路径 ===#
        self.filepath_poi_train = filepaths.poi_train
        self.filepath_poi_test = filepaths.poi_test
        self.filepath_poi_specific = getattr(filepaths, 'poi_specific', '')

        self.filepath_qoi_train = filepaths.qoi_train
        self.filepath_qoi_test = filepaths.qoi_test
        self.filepath_qoi_specific = getattr(filepaths, 'qoi_specific', '')

        #=== 3. 动态对齐样本量 (严格尊奉 options_vae.yaml 里的动态设置) ===#
        if hasattr(hyperp, 'num_data_train'):
            self.num_data_train = hyperp.num_data_train
        else:
            self.num_data_train = hyperp.get('num_data_train', 5000)

        if hasattr(options, 'num_data_test_load'):
            self.num_data_test = options.num_data_test_load
        elif hasattr(options, 'num_data_test'):
            self.num_data_test = options.num_data_test
        else:
            self.num_data_test = options.get('num_data_test_load', 200)

        #=== 4. 噪声与随机种子配置注入 ===#
        self.noise_level = getattr(options, 'noise_level', 0.01)
        self.num_obs_points = getattr(options, 'num_obs_points', 10)
        self.dampening_scalar = 0.001
        self.random_seed = getattr(options, 'random_seed', 4)

###############################################################################
#                                 Load Data                                   #
###############################################################################
    def load_data_train(self):
        print(f'📂 [YAML Control] 正在装载物理训练数据集: {self.filepath_poi_train}.csv')
        self.poi_train, self.qoi_train = self.load_data(
                self.filepath_poi_train, self.filepath_qoi_train, self.num_data_train, dim_qoi=self.qoi_dimensions)
                
    def load_data_test(self):
        print(f'📂 [YAML Control] 正在装载物理测试数据集: {self.filepath_poi_test}.csv')
        self.poi_test, self.qoi_test = self.load_data(
                self.filepath_poi_test, self.filepath_qoi_test, self.num_data_test, dim_qoi=self.qoi_dimensions)

    def load_data_specific(self):
        self.poi_specific, self.qoi_specific = self.load_data(
                self.filepath_poi_specific, self.filepath_qoi_specific, 1, dim_qoi=self.qoi_dimensions)

    def load_data(self, filepath_poi_data, filepath_qoi_data, num_data, dim_qoi):
        start_time_load_data = time.time()

        if not os.path.exists(filepath_poi_data + '.csv'):
            raise FileNotFoundError(f"\n❌ [数据读取失败] 找不到对应的物理 CSV 文件！\n期望路径: {filepath_poi_data}.csv\n请确认当前 YAML 中的先验开关或样本量是否与硬盘生成的实验文件一致。")

        # 1. 鲁棒性读取并检查参数数据
        df_poi_data = pd.read_csv(filepath_poi_data + '.csv')
        poi_raw = df_poi_data.to_numpy().flatten()
        max_samples_poi = len(poi_raw) // self.poi_dimensions

        # 2. 鲁棒性读取并检查观测浓度数据
        df_qoi_data = pd.read_csv(filepath_qoi_data + '.csv')
        qoi_raw = df_qoi_data.to_numpy().flatten()
        max_samples_qoi = len(qoi_raw) // dim_qoi

        # 结合硬盘真实文件行数，做最终的安全切片边界限制（防止越界崩溃）
        safe_samples = min(num_data, max_samples_poi, max_samples_qoi)
        if safe_samples < num_data:
            print(f"⚠️ [Boundary Warning] YAML 要求读 {num_data} 个样本，但物理文件最大仅支持 {safe_samples} 个，已自动截断对齐。")

        # 3. 精确切片并执行高精度二维组装 (Reshape)
        poi_data = poi_raw[0 : safe_samples * self.poi_dimensions].reshape((safe_samples, self.poi_dimensions)).astype(np.float32)
        qoi_data = qoi_raw[0 : safe_samples * dim_qoi].reshape((safe_samples, dim_qoi)).astype(np.float32)

        elapsed_time_load_data = time.time() - start_time_load_data
        print('   🚀 TensorFlow 数据管道成功接收矩阵! 样本量: %d, 耗时: %.4f 秒' %(safe_samples, elapsed_time_load_data))
        return poi_data, qoi_data

###############################################################################
#                                 Add Noise                                   #
###############################################################################
    def add_noise_qoi_train(self):
        self.qoi_train_max = np.max(self.qoi_train)
        self.qoi_train = self.add_noise(self.qoi_train, self.qoi_train_max)
    def add_noise_qoi_test(self):
        self.qoi_test_max = np.max(self.qoi_test)
        self.qoi_test = self.add_noise(self.qoi_test, self.qoi_test_max)
    def add_noise_qoi_specific(self):
        self.qoi_specific_max = np.max(self.qoi_specific)
        self.qoi_specific = self.add_noise(self.qoi_specific, self.qoi_specific_max)

    def add_noise(self, data, data_max):
        np.random.seed(self.random_seed)
        noise = np.random.normal(0, 1, data.shape)
        data += self.noise_level * data_max * noise
        return data

###############################################################################
#                         Noise Regularization Matrix                         #
###############################################################################
    def construct_noise_regularization_matrix_train(self):
        return self.construct_noise_regularization_matrix(self.qoi_train, self.qoi_train_max)
    def construct_noise_regularization_matrix_test(self):
        return self.construct_noise_regularization_matrix(self.qoi_test, self.qoi_test_max)

    def construct_noise_regularization_matrix(self, data, data_max):
        np.random.seed(self.random_seed)
        diagonal = 1 / (self.noise_level * data_max) * np.ones(data.shape[1])
        return diagonal.astype(np.float32)

###############################################################################
#                              Measurement Matrix                             #
###############################################################################
    def construct_measurement_matrix(self):
        measurement_matrix = np.zeros((self.num_obs_points, self.state_dimensions), dtype=np.float32)
        for obs_ind in range(0, self.num_obs_points):
            measurement_matrix[obs_ind, int(self.obs_indices[obs_ind])] = 1
        return measurement_matrix

###############################################################################
#                               Normalize Data                                #
###############################################################################
    def normalize_data_poi_train(self):
        self.poi_train = self.normalize_data(self.poi_train)
    def normalize_data_qoi_train(self):
        self.qoi_train = self.normalize_data(self.qoi_train)
    def normalize_data_poi_test(self):
        self.poi_test = self.normalize_data(self.poi_test)
    def normalize_data_qoi_test(self):
        self.qoi_test = self.normalize_data(self.qoi_test)

    def normalize_data(self, data):
        data = data / np.expand_dims(np.linalg.norm(data, ord=2, axis=1), 1)
        return data