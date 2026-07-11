'''Prediction and plotting routine

In preparation for prediction and plotting, this script will:
    1) Load the obs_dimensions
    2) Specify the input_dimensions and latent_dimensions
    3) Instantiate the DataHandler class
    4) Instantiate the neural network
    5) Load the trained neural network weights
    6) Select and prepare an illustrative test example
    7) Output a prediction of the posterior mean and posterior covariance by
       utilizing the encoder
    8) Draw from the predicted posterior
    9) Predict the state using the draw from the posterior either using the
       modelled or learned (decoder) parameter-to-observable map
    10) Plot the prediction

Inputs:
    - hyperp: dictionary storing set hyperparameter values
    - options: dictionary storing the set options
    - filepaths: instance of the FilePaths class storing the default strings for
                 importing and exporting required objects.

Author: Hwan Goh, Oden Institute, Austin, Texas 2020
'''
'''Plot Predictions and Physics Fields for 2D Advection-Diffusion Inverse Problem

Loads the trained VAE network and visualizes 2D parameters and posterior profiles.
Author: Gemini AI & Scientific Computing Group
Date: 2026
'''
import sys
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

# 注入项目 src 路径
sys.path.insert(0, '/home/jlzhao/uq-vae/codes/src')
sys.path.insert(0, '/home/jlzhao/uq-vae/codes/projects/advection_diffusion_2d')

from utils_data.data_handler import DataHandler
from neural_networks.nn_vae import VAE
from utils_misc.positivity_constraints import positivity_constraint_log_exp

def _reshape_parameter(vector_450):
    return vector_450.reshape((30, 15))

def _plot_field(ax, vector_450, title, cmap='jet', vmin=None, vmax=None):
    matrix_2d = _reshape_parameter(vector_450)
    if vmin is None:
        vmin = np.nanmin(matrix_2d)
    if vmax is None:
        vmax = np.nanmax(matrix_2d)
    im = ax.imshow(
            matrix_2d,
            extent=[0, 1, 0, 1],
            origin='lower',
            cmap=cmap,
            aspect='auto',
            vmin=vmin,
            vmax=vmax)
    ax.set_title(title)
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    return im

def _plot_cross_section(ax, true_val, pred_mean, pred_std, cross_section_y=0.8):
    true_mat = _reshape_parameter(true_val)
    mean_mat = _reshape_parameter(pred_mean)
    std_mat = _reshape_parameter(pred_std)
    y_idx = int(round(cross_section_y * 29))
    x_coords = np.linspace(0, 1, 15)
    ax.plot(x_coords, true_mat[y_idx, :], 'k-', label='True', linewidth=2)
    ax.plot(x_coords, mean_mat[y_idx, :], 'r--', label='VAE Mean', linewidth=2)
    ax.fill_between(
            x_coords,
            mean_mat[y_idx, :] - 2 * std_mat[y_idx, :],
            mean_mat[y_idx, :] + 2 * std_mat[y_idx, :],
            color='red',
            alpha=0.2)
    ax.set_title(f'Cross Section at y={cross_section_y}')
    ax.grid(True, linestyle='--')
    ax.set_xlabel('x')
    ax.set_ylabel('parameter')
    ax.legend(loc='best')

def _format_metric_text(sample_number, true_vec, pred_draw, post_mean):
    error_draw = pred_draw - true_vec
    error_mean = post_mean - true_vec
    rel_error = np.linalg.norm(error_draw) / (np.linalg.norm(true_vec) + 1e-12)
    rmse = np.sqrt(np.mean(error_draw ** 2))
    max_abs_error = np.max(np.abs(error_draw))
    mean_rel_error = np.linalg.norm(error_mean) / (np.linalg.norm(true_vec) + 1e-12)
    return (
            f'sample index: {sample_number}\n'
            f'relative error: {rel_error:.4e}\n'
            f'RMSE: {rmse:.4e}\n'
            f'max abs error: {max_abs_error:.4e}\n'
            f'posterior mean rel. error: {mean_rel_error:.4e}')

def _save_summary_panel(file_path, sample_number,
                        parameter_test_sample, post_mean, pred_draw, post_std):
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    field_vmin = np.nanmin(np.concatenate([parameter_test_sample, post_mean, pred_draw]))
    field_vmax = np.nanmax(np.concatenate([parameter_test_sample, post_mean, pred_draw]))
    err_vec = pred_draw - parameter_test_sample
    err_max = np.max(np.abs(err_vec))
    if err_max == 0:
        err_max = 1e-12

    im0 = _plot_field(axes[0, 0], parameter_test_sample, 'True Parameter',
                      cmap='jet', vmin=field_vmin, vmax=field_vmax)
    im1 = _plot_field(axes[0, 1], post_mean, 'Posterior Mean',
                      cmap='jet', vmin=field_vmin, vmax=field_vmax)
    im2 = _plot_field(axes[0, 2], pred_draw, 'Parameter Prediction',
                      cmap='jet', vmin=field_vmin, vmax=field_vmax)
    fig.colorbar(im0, ax=axes[0, 0], fraction=0.046, pad=0.04)
    fig.colorbar(im1, ax=axes[0, 1], fraction=0.046, pad=0.04)
    fig.colorbar(im2, ax=axes[0, 2], fraction=0.046, pad=0.04)

    im3 = _plot_field(axes[1, 0], err_vec, 'Prediction Error', cmap='bwr',
                      vmin=-err_max, vmax=err_max)
    fig.colorbar(im3, ax=axes[1, 0], fraction=0.046, pad=0.04)

    _plot_cross_section(axes[1, 1], parameter_test_sample, post_mean, post_std)

    axes[1, 2].axis('off')
    axes[1, 2].text(
            0.02,
            0.98,
            _format_metric_text(sample_number, parameter_test_sample, pred_draw, post_mean),
            va='top',
            ha='left',
            fontsize=11,
            family='monospace')
    axes[1, 2].set_title('Metrics')

    fig.suptitle(f'Sample Summary s{sample_number}', fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    fig.savefig(file_path, bbox_inches='tight', dpi=300)
    plt.close(fig)

def pure_plot_2d(vector_450, save_path, title="", cmap="jet", vmin=None, vmax=None):
    fig, ax = plt.subplots(figsize=(6, 5))
    im = _plot_field(ax, vector_450, title, cmap=cmap, vmin=vmin, vmax=vmax)
    fig.colorbar(im, ax=ax)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, bbox_inches='tight', dpi=300)
    plt.close(fig)

def pure_plot_error_map(error_vec, save_path, title="Prediction Error"):
    err_max = np.max(np.abs(error_vec))
    pure_plot_2d(
            error_vec,
            save_path,
            title=title,
            cmap='bwr',
            vmin=-err_max,
            vmax=err_max)

def pure_plot_cross_section(true_val, pred_mean, pred_std, save_path, cross_section_y=0.8):
    fig, ax = plt.subplots(figsize=(7, 4))
    _plot_cross_section(ax, true_val, pred_mean, pred_std, cross_section_y=cross_section_y)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, bbox_inches='tight', dpi=300)
    plt.close(fig)

def predict_and_plot(hyperp, options, filepaths, sample_indices=None,
                     save_individual_plots=False, save_summary_panel=True):
    options.parameter_dimensions = 450
    # 确定网络输入维度
    obs_type = getattr(options, 'obs_type', 'full')
    num_time = getattr(options, 'num_time_steps', 41)
    input_dim = 410 if (obs_type == 'obs' and num_time > 1) else options.num_obs_points
    
    data = DataHandler(hyperp, options, filepaths, np.arange(options.num_obs_points), 450, input_dim, 450)
    data.load_data_test()
    if getattr(options, 'add_noise', False): data.add_noise_qoi_test()
        
    parameter_test = data.poi_test       
    state_obs_test = data.qoi_test       

    # 处理观测维度与网络输入维度不一致的情况
    if state_obs_test.shape[1] == 10 and input_dim == 410:
        print("检测到观测维度广播需求，将 10 维扩展至 410 维。")
        state_obs_test = np.tile(state_obs_test, (1, 41))

    # 默认样本索引
    total_samples = parameter_test.shape[0]
    sample_number = min(15, total_samples - 1)

    if sample_indices is None:
        sample_indices = [sample_number]
    else:
        sample_indices = [int(idx) for idx in sample_indices]

    sample_indices = [idx for idx in sample_indices if 0 <= idx < total_samples]
    if len(sample_indices) == 0:
        raise ValueError('No valid sample indices were provided for plotting.')

    print(f"🎯 正在处理样本索引: {sample_indices} (数据集总大小: {total_samples})...")

    # 加载模型
    nn = VAE(hyperp, options, input_dim, 450, None, None, positivity_constraint_log_exp)
    nn(tf.zeros((1, input_dim)))
    if os.path.exists(filepaths.trained_nn + '.index'):
        nn.load_weights(filepaths.trained_nn).expect_partial()

    for sample_number in sample_indices:
        print(f"🎯 正在处理第 {sample_number} 号样本...")

        parameter_test_sample = parameter_test[sample_number, :]
        state_obs_test_sample = np.expand_dims(state_obs_test[sample_number, :], 0)

        # 后验推理
        post_mean, post_logvar = nn.encoder(tf.convert_to_tensor(state_obs_test_sample, dtype=tf.float32))
        pred_draw = nn.reparameterize(post_mean, post_logvar).numpy().flatten()
        post_mean = post_mean.numpy().flatten()
        post_std = np.exp(0.5 * post_logvar.numpy().flatten())

        if save_summary_panel:
            summary_path = os.path.join(filepaths.directory_figures, f'sample_summary_s{sample_number}.png')
            _save_summary_panel(
                    summary_path,
                    sample_number,
                    parameter_test_sample,
                    post_mean,
                    pred_draw,
                    post_std)

        if save_individual_plots:
            pure_plot_2d(
                    parameter_test_sample,
                    filepaths.figure_parameter_test + f'_s{sample_number}.png',
                    "True Parameter")
            pure_plot_2d(
                    post_mean,
                    filepaths.figure_posterior_mean + f'_s{sample_number}.png',
                    "Posterior Mean")
            pure_plot_2d(
                    pred_draw,
                    filepaths.figure_parameter_pred + f'_s{sample_number}.png',
                    "Parameter Prediction")
            pure_plot_error_map(
                    pred_draw - parameter_test_sample,
                    os.path.join(filepaths.directory_figures, f'parameter_error_map_s{sample_number}.png'),
                    "Prediction Error")
            pure_plot_cross_section(
                    parameter_test_sample,
                    post_mean,
                    post_std,
                    filepaths.figure_parameter_cross_section + f'_s{sample_number}.png')

    print("预测绘图完成。")
