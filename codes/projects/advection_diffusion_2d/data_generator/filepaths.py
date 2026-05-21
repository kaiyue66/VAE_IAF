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

        # 文件名模板（与原作者一致）
        self.filename_prior_mean = 'prior_mean.csv'
        self.filename_prior_cov = 'prior_cov.csv'
        self.filename_prior_chol = 'prior_chol.csv'
        self.filename_parameter = 'parameter_{:05d}.csv'
        self.filename_state = 'state_{:05d}.csv'
        self.filename_observation = 'observation_{:05d}.csv'
        self.filename_obs_points = 'obs_points.csv'
        self.filename_obs_values = 'obs_values.csv'
        self.filename_obs_noise = 'obs_noise.csv'
