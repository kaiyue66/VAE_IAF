import numpy as np
import yaml
import os
import sys
import dolfin as fe
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from filepaths import FilePaths
from forward_functions import forward_model
from dataset_io import save_parameter, save_state
from prior_io import save_prior, load_prior

class Options:
    """配置类，从 yaml 文件读取参数"""
    def __init__(self):
        # 读取 options_vae.yaml
        config_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                  'config_files')
        options_path = os.path.join(config_dir, 'options_vae.yaml')
        hyper_path = os.path.join(config_dir, 'hyperparameters_vae.yaml')

        with open(options_path, 'r') as f:
            opt = yaml.safe_load(f)
        with open(hyper_path, 'r') as f:
            hyp = yaml.safe_load(f)

        # 设置 2D 对流扩散标志
        self.advection_diffusion = 1

        # 数据量
        self.num_data = opt.get('num_data_train_load', 5000)
        self.num_data_test = opt.get('num_data_test_load', 200)
        self.num_data_test_final = opt.get('num_data_test', 200)

        # 参数维度
        self.parameter_dimensions = opt.get('parameter_dimensions', 450)
        self.mesh_dimensions = self.parameter_dimensions  # 节点数

        # 观测点数量
        self.num_obs_points = opt.get('num_obs_points', 10)

        # 先验设置（使用 autocorrelation prior）
        self.prior_type_full = True
        self.prior_mean_full = opt.get('prior_mean_ac_train', 2.0)
        self.prior_variance = opt.get('prior_variance_ac_train', 2.0)
        self.prior_corr = opt.get('prior_corr_ac_train', 0.3)

        # 是否构造先验并保存
        self.construct_prior = True
        self.draw_and_save_parameters = True

        # 时间参数
        self.time_dt = opt.get('time_dt', 0.1)
        self.time_obs = opt.get('time_obs', 0.2)

        # 随机种子
        self.random_seed = opt.get('random_seed', 4)

        # 其他必要参数（用于 FilePaths）
        self.directory_dataset = '/home/jlzhao/uq-vae/datasets/advection_diffusion_2d/'
        self.project_name = 'advection_diffusion_2d'

        # 训练超参数（部分可能用到）
        self.num_epochs = hyp.get('num_epochs', 1000)
        self.batch_size = hyp.get('batch_size', 5)

        # 生成训练/测试标志
        self.generate_train_data = False
        self.generate_test_data = True

def main():
    options = Options()
    filepaths = FilePaths(options)

    # 设置随机种子
    np.random.seed(options.random_seed)

    # 1. 构造先验（RBF 协方差矩阵）
    # 生成网格节点坐标（与 forward_functions 中一致）
    # 使用 UnitSquareMesh(14,29) 的节点坐标
    
    mesh = fe.UnitSquareMesh(14, 29)
    V = fe.FunctionSpace(mesh, 'CG', 1)
    coords = V.tabulate_dof_coordinates().reshape((-1, 2))
    n_nodes = coords.shape[0]
    assert n_nodes == options.parameter_dimensions, \
        f"Mesh nodes {n_nodes} != parameter_dimensions {options.parameter_dimensions}"

    # 计算距离矩阵
    dist_matrix = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)

    # 使用指数平方协方差（RBF）
    variance = options.prior_variance
    corr = options.prior_corr
    # 长度尺度 l = corr（这里 corr 作为长度尺度）
    l = corr
    cov_matrix = variance * np.exp(-dist_matrix**2 / (2 * l**2))

    # 均值向量
    mean_vector = np.full(n_nodes, options.prior_mean_full)

    # 计算 Cholesky 分解
    try:
        L = np.linalg.cholesky(cov_matrix)
    except np.linalg.LinAlgError:
        # 添加微小正则化
        cov_matrix += 1e-10 * np.eye(n_nodes)
        L = np.linalg.cholesky(cov_matrix)

    # 计算逆矩阵
    cov_inv = np.linalg.inv(cov_matrix)
    L_inv = np.linalg.inv(L)

    # 保存先验（使用 prior_io 的 save_prior 函数）
    save_prior(filepaths, mean_vector, cov_matrix, cov_inv, L, L_inv)

    # 2. 生成固定观测点（所有样本使用相同观测点）
    np.random.seed(options.random_seed)
    # 在 [0,1]^2 内随机生成观测点
    obs_points = np.random.rand(options.num_obs_points, 2)

    # 3. 生成参数并求解
    # 存储所有参数和状态
    all_parameters = np.zeros((options.num_data, n_nodes))
    all_states_obs = np.zeros((options.num_data, options.num_obs_points))
    all_states_full = np.zeros((options.num_data, n_nodes))

    for i in range(options.num_data):
        # 从先验采样参数
        z = np.random.randn(n_nodes)
        parameter = mean_vector + L @ z
        all_parameters[i, :] = parameter

        # 求解前向模型（传入固定观测点）
        state_obs, state_full = forward_model(options, parameter, obs_points)
        all_states_obs[i, :] = state_obs
        all_states_full[i, :] = state_full

        # 进度输出
        if (i + 1) % 100 == 0:
            print(f"Generated {i+1}/{options.num_data} samples")

    # 保存所有参数和状态（使用 dataset_io 的函数）
    save_parameter(filepaths, all_parameters)
    save_state(filepaths, np.arange(options.num_obs_points), all_states_obs, all_states_full)

    # 保存观测点坐标
    np.savetxt(filepaths.obs_points, obs_points, delimiter=',')

    print("Data generation complete.")

if __name__ == '__main__':
    main()
