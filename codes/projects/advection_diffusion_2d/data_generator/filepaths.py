'''Constructs project specific filepaths for saving generated objects

Author: Hwan Goh, Oden Institute, Austin, Texas 2020
Modified for 2D Advection-Diffusion 2026
'''
import os
import sys
sys.path.insert(0, '/home/jlzhao/uq-vae/codes/src')
from utils_io.value_to_string import value_to_string

###############################################################################
#                               Project File Paths                            #
###############################################################################
class FilePaths:
    def __init__(self, options):

        ################
        #   Case Name  #
        ################
        #=== Defining Filenames ===#
        data_options = 'm%d_n%d'%(options.mesh_dimensions, options.parameter_dimensions)
        
        #=========================================
        #  直接固定为 2D Poisson 数据路径（无判断）
        #=========================================
        self.directory_dataset = '/home/jlzhao/uq-vae/datasets/advection_diffusion_2d/advection_diffusion_2d/'
        project_name = 'advection_diffusion_2d'
        
        # 拼接最终数据集路径并自动创建文件夹；与 utils_project.FilePathsProject 保持一致
        self.directory_dataset += data_options + '/'
        if not os.path.exists(self.directory_dataset):
            os.makedirs(self.directory_dataset, exist_ok=True)
        print('directory_dataset: %s'%(self.directory_dataset))

        #=== Train or Test ===#
        train_or_test = 'train_'
        if getattr(options, 'generate_train_data', False) == True:
            train_or_test = 'train_'
        if getattr(options, 'generate_test_data', False) == True:
            train_or_test = 'test_'

        #=== Prior Properties (🌟 原汁原味恢复原生先验后缀动态组装) ===#
        prior_string = 'full_default'
        
        if getattr(options, 'prior_type_identity', False):
            prior_string = self.prior_string('identity', options.prior_mean_identity)
        if getattr(options, 'prior_type_diag', False):
            prior_string = self.prior_string_diag('diag', options.prior_mean_diag)
        if getattr(options, 'prior_type_full', False):
            prior_string = self.prior_string_full('full', options.prior_mean_full)
        if getattr(options, 'prior_type_laplacian', False):
            prior_string = self.prior_string('laplacian', options.prior_mean_laplacian)
            
        # 🌟 核心对齐：让数据生成端根据 YAML 里的开关，自动算出来带特定参数的特征尾缀
        if getattr(options, 'prior_type_blp_reg', False) or getattr(options, 'prior_type_blp_train', False) or getattr(options, 'prior_type_blp_test', False):
            if train_or_test == 'train_':
                prior_string = self.prior_string_blp('blp', options.prior_mean_blp_train, options.prior_gamma_blp_train, options.prior_delta_blp_train)
            else:
                prior_string = self.prior_string_blp('blp', options.prior_mean_blp_test, options.prior_gamma_blp_test, options.prior_delta_blp_test)
                
        if getattr(options, 'prior_type_ac_reg', False) or getattr(options, 'prior_type_ac_train', False) or getattr(options, 'prior_type_ac_test', False):
            if train_or_test == 'train_':
                prior_string = self.prior_string_ac('ac', options.prior_mean_ac_train, options.prior_variance_ac_train, options.prior_corr_ac_train)
            else:
                prior_string = self.prior_string_ac('ac', options.prior_mean_ac_test, options.prior_variance_ac_test, options.prior_corr_ac_test)

        ################
        #   Datasets   #
        ################
        self.forward_matrix = self.directory_dataset + project_name + '_forward_matrix_' + data_options

        #=== Parameters ===#
        self.parameter = self.directory_dataset + project_name + '_parameter_' + train_or_test + 'd%d_' %(options.num_data) + data_options + '_' + prior_string

        #=== State ===#
        self.obs_indices = self.directory_dataset + project_name + '_obs_indices_' + 'o%d_'%(options.num_obs_points) + data_options
        self.state_full = self.directory_dataset + project_name + '_state_full_' + train_or_test + 'd%d_' %(options.num_data) + data_options + '_' + prior_string
        self.state_obs = self.directory_dataset + project_name + '_state_obs_' + train_or_test + 'o%d_d%d_'%(options.num_obs_points, options.num_data) + data_options + '_' + prior_string

        #=== Prior ===#
        self.prior_mean = self.directory_dataset + 'prior_mean_' + data_options + '_' + prior_string
        self.prior_covariance = self.directory_dataset + 'prior_covariance_' + data_options + '_' + prior_string
        self.prior_covariance_inverse = self.directory_dataset + 'prior_covariance_inverse_' + data_options + '_' + prior_string
        self.prior_covariance_cholesky = self.directory_dataset + 'prior_covariance_cholesky_' + data_options + '_' + prior_string
        self.prior_covariance_cholesky_inverse = self.directory_dataset + 'prior_covariance_cholesky_inverse_' + data_options + '_' + prior_string

        self.obs_points = self.directory_dataset + 'obs_points.csv'
        self.directory_figures = 'Figures/'

    ###############################################################################
    #                               Prior Strings                                 #
    ###############################################################################
    def prior_string_diag(self, prior_type, mean):
        return '%s_%s'%(prior_type, value_to_string(mean))

    def prior_string_full(self, prior_type, mean):
        return '%s_%s'%(prior_type, value_to_string(mean))
        
    def prior_string(self, prior_type, mean):
        return '%s_%s'%(prior_type, value_to_string(mean))

    def prior_string_blp(self, prior_type, mean, gamma, delta):
        return '%s_%s_%s_%s'%(prior_type, value_to_string(mean), value_to_string(gamma), value_to_string(delta))

    def prior_string_ac(self, prior_type, mean, variance, corr):
        return '%s_%s_%s_%s'%(prior_type, mean, value_to_string(variance), value_to_string(corr))
