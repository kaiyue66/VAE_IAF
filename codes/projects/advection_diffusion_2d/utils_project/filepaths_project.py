'''Constructs filepaths for saving and loading project specific objects

This class contains the strings associated to project specific objects.
The majority of these strings are associated with loading the required objects.
However, this code also constructs the string case_name which identifies the
outputs of training, prediction and plotting.

You will need to specify:
    - directory_dataset: the directory containing your dataset
    - project_name: the name of your project
    - data_string: strings detailing the properties of the dataset
    - prior_string_: strings detailing the location of prior models used for
                     regularization, generating the training set and
                     generating the testing set
    - poi_: strings detailing the location of the training and testing set of
            the parameter-of-interest
    - qoi_: strings detailing the location of the training and testing set of
            the quantity-of-interest

Inputs:
    - options: dictionary storing the set options

Author: Hwan Goh, Oden Institute, Austin, Texas 2020
'''
import os
import sys

# 注入项目核心库
sys.path.insert(0, '/home/jlzhao/uq-vae/codes/src')
from utils_io.value_to_string import value_to_string

class FilePathsProject:
    def __init__(self, options):

        project_name = 'advection_diffusion_2d_'
        
        flow_string = 'pure_advection'
        if getattr(options, 'flow_navier_stokes', False): flow_string = 'navier_stokes'
        if getattr(options, 'flow_darcy', False): flow_string = 'darcy'

        time_stepping_string = 'imp'
        if getattr(options, 'time_stepping_erk4', False): time_stepping_string = 'erk4'
        if getattr(options, 'time_stepping_lserk4', False): time_stepping_string = 'lserk4'

        num_nodes_string = 'm%d_n%d'%(options.parameter_dimensions, options.parameter_dimensions)
        data_options = num_nodes_string + '_' + flow_string + '_' + time_stepping_string
        
        base_dir = '/home/jlzhao/uq-vae/datasets/advection_diffusion_2d/advection_diffusion_2d/'
        directory_dataset = os.path.join(base_dir, num_nodes_string) + '/'
        os.makedirs(directory_dataset, exist_ok=True)

        num_data_train = options.get('num_data_train_load', 5000)
        num_data_test = options.get('num_data_test_load', 200)

        #=== Data Type ===#
        obs_string = 'obs_o%d'%(options.num_obs_points) if getattr(options, 'obs_type', 'full') == 'obs' else 'full'
        noise_string = 'ns%s_%d'%(value_to_string(options.noise_level), options.num_obs_points) if getattr(options, 'add_noise', False) else 'ns0'
        data_string = data_options + '_' + obs_string + '_' + noise_string + '_'

        #=== 🌟 自动识别 YAML 中的先验类型，动态拼接对应的物理文件名 ===#
        prior_string = 'default'
        
        # 弹性捕获 AC 或 BLP 先验，不管 YAML 怎么改，后缀都会自动跟着变！
        if getattr(options, 'prior_type_ac_train', False) or getattr(options, 'prior_type_ac_reg', False):
            mean = getattr(options, 'prior_mean_ac_train', getattr(options, 'prior_mean_ac_reg', 2))
            var = getattr(options, 'prior_variance_ac_train', getattr(options, 'prior_variance_ac_reg', 2.0))
            corr = getattr(options, 'prior_corr_ac_train', getattr(options, 'prior_corr_ac_reg', 0.3))
            prior_string = self.prior_string_ac('ac', mean, var, corr)
            
        elif getattr(options, 'prior_type_blp_train', False) or getattr(options, 'prior_type_blp_reg', False):
            mean = getattr(options, 'prior_mean_blp_train', getattr(options, 'prior_mean_blp_reg', 2))
            gamma = getattr(options, 'prior_gamma_blp_train', getattr(options, 'prior_gamma_blp_reg', 0.1))
            delta = getattr(options, 'prior_delta_blp_train', getattr(options, 'prior_delta_blp_reg', 0.5))
            prior_string = self.prior_string_blp('blp', mean, gamma, delta)

        self.prior_string_reg = prior_string
        self.prior_string_train = prior_string
        self.prior_string_test = prior_string

        self.case_name = project_name + data_string + prior_string

        #=== 🚀 数据集路径拼接 (严格加上 prior_string) ===#
        self.obs_indices = directory_dataset + project_name + 'obs_indices_o%d_'%(options.num_obs_points) + num_nodes_string
        
        self.poi_train = directory_dataset + project_name + 'parameter_train_d%d_'%(num_data_train) + num_nodes_string + '_' + prior_string
        self.poi_test = directory_dataset + project_name + 'parameter_test_d%d_'%(num_data_test) + num_nodes_string + '_' + prior_string
        self.poi_specific = directory_dataset + project_name + 'parameter_blob_' + num_nodes_string
        
        qoi_base = 'state_obs_' if getattr(options, 'obs_type', 'full') == 'obs' else 'state_full_'
        self.qoi_train = directory_dataset + project_name + qoi_base + 'train_o%d_d%d_'%(options.num_obs_points, num_data_train) + num_nodes_string + '_' + prior_string
        self.qoi_test = directory_dataset + project_name + qoi_base + 'test_o%d_d%d_'%(options.num_obs_points, num_data_test) + num_nodes_string + '_' + prior_string
        self.qoi_specific = directory_dataset + project_name + 'state_blob_' + obs_string + '_' + num_nodes_string

        #=== 🚀 Prior 矩阵路径 (修复重点：之前这里漏加了 prior_string) ===#
        self.prior_mean = directory_dataset + 'prior_mean_' + num_nodes_string + '_' + prior_string
        self.prior_covariance = directory_dataset + 'prior_covariance_' + num_nodes_string + '_' + prior_string
        self.prior_covariance_inverse = directory_dataset + 'prior_covariance_inverse_' + num_nodes_string + '_' + prior_string
        self.prior_covariance_cholesky = directory_dataset + 'prior_covariance_cholesky_' + num_nodes_string + '_' + prior_string
        self.prior_covariance_cholesky_inverse = directory_dataset + 'prior_covariance_cholesky_inverse_' + num_nodes_string + '_' + prior_string

        #=== FEM Operators ===#
        self.fem_operator_spatial = directory_dataset + 'fem_operator_spatial_' + num_nodes_string
        self.fem_operator_implicit_ts = directory_dataset + 'fem_operator_implicit_ts_' + num_nodes_string
        self.fem_operator_implicit_ts_rhs = directory_dataset + 'fem_operator_implicit_ts_rhs_' + num_nodes_string

    def prior_string_blp(self, prior_type, mean, gamma, delta):
        return '%s_%s_%s_%s'%(prior_type, value_to_string(mean), value_to_string(gamma), value_to_string(delta))

    def prior_string_ac(self, prior_type, mean, variance, corr):
        return '%s_%s_%s_%s'%(prior_type, value_to_string(mean), value_to_string(variance), value_to_string(corr))