'''Plotting routine for metrics stored in storage_array_

Author: Hwan Goh, Oden Institute, Austin, Texas 2020
'''
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

plt.ioff()

###############################################################################
#                                Plot Metrics                                 #
###############################################################################
def plot_and_save_metrics(hyperp, options, filepaths):
    print('================================')
    print('        Plotting Metrics        ')
    print('================================')

    dpi = 100

    # 确保输出目录存在
    if hasattr(filepaths, 'directory_figures'):
        os.makedirs(filepaths.directory_figures, exist_ok=True)
    else:
        filepaths.directory_figures = 'Figures'
        os.makedirs(filepaths.directory_figures, exist_ok=True)

    # 读取训练日志
    metrics_path = filepaths.trained_nn + "_metrics" + '.csv'
    print(f'Loading Metrics from: {metrics_path}')
    
    if not os.path.exists(metrics_path):
        print(f"❌ 错误：找不到日志文件 {metrics_path}，请确认 VAE 网络是否已经训练完成并落盘！")
        return

    df_metrics = pd.read_csv(metrics_path)
    array_metrics = df_metrics.to_numpy()

    # 使用日志中的实际 epoch 数
    actual_epochs = array_metrics.shape[0]
    print(f'检测到有效的训练日志共: {actual_epochs} 轮 (Epochs)')
    x_axis = np.arange(1, actual_epochs + 1)

    ####################
    #   Load Metrics   #
    ####################
    # 按 CSV 列索引读取指标
    storage_array_loss_train = array_metrics[:, 0]
    storage_array_loss_train_VAE = array_metrics[:, 1]
    storage_array_loss_train_encoder = array_metrics[:, 2]
    
    storage_array_relative_error_input_VAE = array_metrics[:, 10]
    storage_array_relative_error_latent_encoder = array_metrics[:, 11]
    storage_array_relative_error_input_decoder = array_metrics[:, 12]
    
    # 读取梯度范数列（如存在）
    if array_metrics.shape[1] > 13:
        storage_array_relative_gradient_norm = array_metrics[:, 13]
        has_grad_norm = True
    else:
        has_grad_norm = False

    ################
    #   Plotting   #
    ################
    
    # 总损失
    fig_loss = plt.figure()
    plt.plot(x_axis, np.log(storage_array_loss_train + 1e-12))
    plt.title('Log-Loss for Training Neural Network')
    plt.xlabel('Epochs')
    plt.ylabel('Log-Loss')
    plt.grid(True, linestyle='--', alpha=0.5)
    figures_savefile_name = os.path.join(filepaths.directory_figures, 'loss.png')
    plt.savefig(figures_savefile_name, dpi=dpi, bbox_inches='tight')
    plt.close(fig_loss)

    # VAE 损失
    fig_loss = plt.figure()
    plt.plot(x_axis, np.log(storage_array_loss_train_VAE + 1e-12))
    plt.title('Log-Loss for VAE')
    plt.xlabel('Epochs')
    plt.ylabel('Log-Loss')
    plt.grid(True, linestyle='--', alpha=0.5)
    figures_savefile_name = os.path.join(filepaths.directory_figures, 'loss_autoencoder.png')
    plt.savefig(figures_savefile_name, dpi=dpi, bbox_inches='tight')
    plt.close(fig_loss)

    # Encoder 损失
    fig_loss = plt.figure()
    plt.plot(x_axis, np.log(storage_array_loss_train_encoder + 1e-12))
    plt.title('Log-Loss for Encoder')
    plt.xlabel('Epochs')
    plt.ylabel('Log-Loss')
    plt.grid(True, linestyle='--', alpha=0.5)
    figures_savefile_name = os.path.join(filepaths.directory_figures, 'loss_encoder.png')
    plt.savefig(figures_savefile_name, dpi=dpi, bbox_inches='tight')
    plt.close(fig_loss)

    # Autoencoder 相对误差
    fig_accuracy = plt.figure()
    plt.plot(x_axis, storage_array_relative_error_input_VAE)
    plt.title('Relative Error for Autoencoder')
    plt.xlabel('Epochs')
    plt.ylabel('Relative Error')
    plt.grid(True, linestyle='--', alpha=0.5)
    figures_savefile_name = os.path.join(filepaths.directory_figures, 'relative_error_autoencoder.png')
    plt.savefig(figures_savefile_name, dpi=dpi, bbox_inches='tight')
    plt.close(fig_accuracy)

    # Encoder 相对误差
    fig_accuracy = plt.figure()
    plt.plot(x_axis, storage_array_relative_error_latent_encoder)
    plt.title('Relative Error for Encoder')
    plt.xlabel('Epochs')
    plt.ylabel('Relative Error')
    plt.grid(True, linestyle='--', alpha=0.5)
    figures_savefile_name = os.path.join(filepaths.directory_figures, 'relative_error_encoder.png')
    plt.savefig(figures_savefile_name, dpi=dpi, bbox_inches='tight')
    plt.close(fig_accuracy)

    # Decoder 相对误差
    fig_accuracy = plt.figure()
    plt.plot(x_axis, storage_array_relative_error_input_decoder)
    plt.title('Relative Error for Decoder')
    plt.xlabel('Epochs')
    plt.ylabel('Relative Error')
    plt.grid(True, linestyle='--', alpha=0.5)
    figures_savefile_name = os.path.join(filepaths.directory_figures, 'relative_error_decoder.png')
    plt.savefig(figures_savefile_name, dpi=dpi, bbox_inches='tight')
    plt.close(fig_accuracy)

    # 梯度范数
    if has_grad_norm:
        fig_gradient_norm = plt.figure()
        plt.plot(x_axis, storage_array_relative_gradient_norm)
        plt.title('Relative Gradient Norm')
        plt.xlabel('Epochs')
        plt.ylabel('Relative Norm')
        plt.grid(True, linestyle='--', alpha=0.5)
        figures_savefile_name = os.path.join(filepaths.directory_figures, 'relative_error_gradient_norm.png')
        plt.savefig(figures_savefile_name, dpi=dpi, bbox_inches='tight')
        plt.close(fig_gradient_norm)

    print('训练指标图已保存。')
