import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

class FilePaths:
    def __init__(self, options):
        # 如果 options 中有 advection_diffusion 标志，则使用独立路径
        if hasattr(options, 'advection_diffusion') and options.advection_diffusion == 1:
            self.directory_dataset = '/home/jlzhao/uq-vae/datasets/advection_diffusion_2d/'
            self.project_name = 'advection_diffusion_2d'
        else:
            self.directory_dataset = options.directory_dataset
            self.project_name = options.project_name

        # 确保目录存在
        os.makedirs(self.directory_dataset, exist_ok=True)

        # 定义子目录
        self.directory_parameters = os.path.join(self.directory_dataset, 'parameters')
        self.directory_states = os.path.join(self.directory_dataset, 'states')
        self.directory_prior = os.path.join(self.directory_dataset, 'prior')
        self.directory_observations = os.path.join(self.directory_dataset, 'observations')

        # 创建子目录
        for d in [self.directory_parameters, self.directory_states,
                  self.directory_prior, self.directory_observations]:
            os.makedirs(d, exist_ok=True)

        # 文件名模板（与 dataset_io.py 和 prior_io.py 一致）
        self.filename_prior_mean = 'prior_mean'
        self.filename_prior_covariance = 'prior_covariance'
        self.filename_prior_covariance_inverse = 'prior_covariance_inverse'
        self.filename_prior_covariance_cholesky = 'prior_covariance_cholesky'
        self.filename_prior_covariance_cholesky_inverse = 'prior_covariance_cholesky_inverse'
        self.filename_parameter = 'parameter'
        self.filename_state_full = 'state_full'
        self.filename_obs_indices = 'obs_indices'
        self.filename_state_obs = 'state_obs'
        self.filename_obs_points = 'obs_points'
        self.filename_obs_values = 'obs_values'
        self.filename_obs_noise = 'obs_noise'

        # 完整路径属性（供 dataset_io.py 和 prior_io.py 使用）
        self.prior_mean = os.path.join(self.directory_prior, self.filename_prior_mean)
        self.prior_covariance = os.path.join(self.directory_prior, self.filename_prior_covariance)
        self.prior_covariance_inverse = os.path.join(self.directory_prior, self.filename_prior_covariance_inverse)
        self.prior_covariance_cholesky = os.path.join(self.directory_prior, self.filename_prior_covariance_cholesky)
        self.prior_covariance_cholesky_inverse = os.path.join(self.directory_prior, self.filename_prior_covariance_cholesky_inverse)
        self.parameter = os.path.join(self.directory_parameters, self.filename_parameter)
        self.state_full = os.path.join(self.directory_states, self.filename_state_full)
        self.obs_indices = os.path.join(self.directory_observations, self.filename_obs_indices)
        self.state_obs = os.path.join(self.directory_observations, self.filename_state_obs)
        self.obs_points = os.path.join(self.directory_observations, self.filename_obs_points)
