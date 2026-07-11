import os
import numpy as np
import pandas as pd
import dolfin as fe
import yaml

options_file = '../config_files/options_vae.yaml'
# options_file = '../config_files/options_vaeiaf.yaml'

def get_velocity(options):
    velocity = options.get('velocity', None)
    if velocity is None:
        velocity = [options.get('velocity_x', 1.0),
                    options.get('velocity_y', 0.5)]
    return (float(velocity[0]), float(velocity[1]))

def main():
    print("⚙️ 正在拉起 FEniCS 引擎组装 2D 物理偏微分方程矩阵...")
    script_dir = os.path.dirname(os.path.abspath(__file__))
    options_path = os.path.abspath(os.path.join(script_dir, options_file))
    with open(options_path, 'r') as f:
        options = yaml.safe_load(f)

    # 1. 建立网格与有限元空间
    mesh = fe.UnitSquareMesh(14, 29)
    V = fe.FunctionSpace(mesh, 'CG', 1)
    c = fe.TrialFunction(V)
    v = fe.TestFunction(V)

    # 2. 物理与时间参数 (严格对齐你的 options_vae.yaml)
    dt = options.get('time_dt', 0.1)
    kappa = options.get('kappa', 0.001)
    velocity_value = get_velocity(options)
    velocity = fe.Constant(velocity_value)
    diffusivity = fe.Constant(kappa)
    print("options_file: %s"%(options_path))
    print("PDE parameters: dt=%s, kappa=%s, velocity=%s"%(
            dt, kappa, velocity_value))

    # 边界条件
    def boundary_marker(x, on_boundary): return on_boundary
    bc = fe.DirichletBC(V, fe.Constant(0.0), boundary_marker)

    # 3. 组装三大核心物理算子矩阵
    # (a) 空间算子 (对流 + 扩散)
    a_spatial = (fe.dot(velocity, fe.grad(c)) * v * fe.dx + diffusivity * fe.dot(fe.grad(c), fe.grad(v)) * fe.dx)
    A_spatial = fe.assemble(a_spatial)
    bc.apply(A_spatial)

    # (b) 隐式时间步进算子 (质量 + 空间)
    a_implicit = c * v * fe.dx + dt * a_spatial
    A_implicit = fe.assemble(a_implicit)
    bc.apply(A_implicit)

    # (c) 右端项质量算子
    a_rhs = c * v * fe.dx
    A_rhs = fe.assemble(a_rhs)

    # 4. 提取为高精度 NumPy 数组
    mat_spatial = A_spatial.array().astype(np.float32)
    mat_implicit = A_implicit.array().astype(np.float32)
    mat_rhs = A_rhs.array().astype(np.float32)
    boundary_dofs = np.array(sorted(bc.get_boundary_values().keys()), dtype=int)
    mat_rhs[boundary_dofs, :] = 0.0
    mat_rhs[:, boundary_dofs] = 0.0

    # 5. 落盘到你的绝对路径仓库中
    out_dir = '/home/jlzhao/uq-vae/datasets/advection_diffusion_2d/advection_diffusion_2d/m450_n450/'
    os.makedirs(out_dir, exist_ok=True)

    # 强行平铺为一维 CSV，迎合原作者的 TensorFlow 加载习惯
    pd.DataFrame({'fem_operator': mat_spatial.flatten()}).to_csv(out_dir + 'fem_operator_spatial_m450_n450.csv', index=False)
    pd.DataFrame({'fem_operator': mat_implicit.flatten()}).to_csv(out_dir + 'fem_operator_implicit_ts_m450_n450.csv', index=False)
    pd.DataFrame({'fem_operator': mat_rhs.flatten()}).to_csv(out_dir + 'fem_operator_implicit_ts_rhs_m450_n450.csv', index=False)

    print("🎉 恭喜！三大物理 FEM 算子矩阵全部安全落盘！快去跑你的神经网络吧！")

if __name__ == '__main__':
    main()
