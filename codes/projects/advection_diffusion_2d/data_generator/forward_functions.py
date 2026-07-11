'''2D Advection-Diffusion Forward Model Solver with Analytical Jacobian

Solves: dc/dt + u·grad(c) = d*div(grad(c))
And computes the Exact Jacobian Matrix via Sensitivity Equation Method.

Author: Gemini AI Scientific Computing Group
Date: 2026
'''
import os
import sys
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse import linalg as sparse_linalg

try:
    import dolfin as fe
except Exception as exc:
    raise RuntimeError(
            "Failed to import dolfin. Use the FEniCS environment, for example: "
            "conda run -n fenics_legacy python <script>.") from exc

def get_velocity(options):
    velocity = getattr(options, 'velocity', None)
    if velocity is None:
        velocity_x = getattr(options, 'velocity_x', 1.0)
        velocity_y = getattr(options, 'velocity_y', 0.5)
        velocity = [velocity_x, velocity_y]
    return (float(velocity[0]), float(velocity[1]))

def load_fem_operators_matrix(options, directory_dataset):
    """Load saved FEM time-stepping matrices for NumPy/SciPy matrix marching."""
    n_nodes = int(options.parameter_dimensions)
    num_nodes_string = 'm%d_n%d'%(n_nodes, n_nodes)

    implicit_path = os.path.join(
            directory_dataset,
            'fem_operator_implicit_ts_' + num_nodes_string + '.csv')
    rhs_path = os.path.join(
            directory_dataset,
            'fem_operator_implicit_ts_rhs_' + num_nodes_string + '.csv')

    fem_operator_implicit_ts = pd.read_csv(
            implicit_path).to_numpy().reshape((n_nodes, n_nodes))
    fem_operator_implicit_ts_rhs = pd.read_csv(
            rhs_path).to_numpy().reshape((n_nodes, n_nodes))

    fem_operators = {
            'fem_operator_implicit_ts': sparse.csc_matrix(
                    fem_operator_implicit_ts.astype(np.float64)),
            'fem_operator_implicit_ts_rhs': sparse.csr_matrix(
                    fem_operator_implicit_ts_rhs.astype(np.float64)),
            'implicit_path': implicit_path,
            'rhs_path': rhs_path,
    }
    _prepare_matrix_forward_cache(options, fem_operators)
    return fem_operators

def _infer_boundary_indices_from_rhs(rhs_operator):
    row_abs_sum = np.asarray(np.abs(rhs_operator).sum(axis=1)).reshape(-1)
    col_abs_sum = np.asarray(np.abs(rhs_operator).sum(axis=0)).reshape(-1)
    return np.where((row_abs_sum == 0.0) & (col_abs_sum == 0.0))[0].astype(int)

def _prepare_matrix_forward_cache(options, fem_operators):
    if 'implicit_lu' not in fem_operators:
        fem_operators['implicit_lu'] = sparse_linalg.splu(
                fem_operators['fem_operator_implicit_ts'])

    if 'boundary_indices' not in fem_operators:
        fem_operators['boundary_indices'] = _infer_boundary_indices_from_rhs(
                fem_operators['fem_operator_implicit_ts_rhs'])

    fem_operators.setdefault('jacobian_cache', {})
    return fem_operators

def _matrix_final_jacobian(options, obs_indices, fem_operators):
    n_nodes = int(options.parameter_dimensions)
    num_time_steps = getattr(options, 'num_time_steps', 1)
    num_steps = num_time_steps - 1
    obs_indices = tuple(np.asarray(obs_indices, dtype=int).flatten().tolist())
    cache_key = (num_steps, obs_indices)
    jacobian_cache = fem_operators['jacobian_cache']
    if cache_key in jacobian_cache:
        return jacobian_cache[cache_key]

    lu = fem_operators['implicit_lu']
    rhs_operator = fem_operators['fem_operator_implicit_ts_rhs']
    boundary_indices = fem_operators['boundary_indices']

    jac_full = np.eye(n_nodes, dtype=np.float64)
    jac_full[boundary_indices, :] = 0.0
    for _ in range(num_steps):
        jac_full = lu.solve(rhs_operator.dot(jac_full))
        jac_full[boundary_indices, :] = 0.0

    jac_obs = jac_full[np.asarray(obs_indices, dtype=int), :]
    jacobian_cache[cache_key] = (jac_obs, jac_full)
    return jacobian_cache[cache_key]

def forward_model_matrix(options, parameter, obs_indices, fem_operators):
    """
    Matrix time-marching version of forward_model.

    Uses the saved FEM implicit Euler matrices:
        c_{n+1} = solve(A_implicit, A_rhs @ c_n)

    The Jacobian matches the existing FEniCS forward_model convention: it is
    the final-time observed-state Jacobian, with shape
    (num_obs_points, parameter_dimensions), not the full time-series Jacobian.
    """
    _prepare_matrix_forward_cache(options, fem_operators)

    n_nodes = int(options.parameter_dimensions)
    num_time_steps = getattr(options, 'num_time_steps', 1)
    obs_indices = np.asarray(obs_indices, dtype=int).flatten()
    boundary_indices = fem_operators['boundary_indices']
    lu = fem_operators['implicit_lu']
    rhs_operator = fem_operators['fem_operator_implicit_ts_rhs']

    state_current = np.asarray(parameter, dtype=np.float64).reshape(n_nodes).copy()
    state_current[boundary_indices] = 0.0
    state_obs_time_series = [state_current[obs_indices].copy()]

    for _ in range(1, num_time_steps):
        state_current = lu.solve(rhs_operator.dot(state_current))
        state_current[boundary_indices] = 0.0
        state_obs_time_series.append(state_current[obs_indices].copy())

    state_obs = np.asarray(state_obs_time_series).reshape(-1)
    state_full = state_current.copy()
    Jac_obs, Jac_full = _matrix_final_jacobian(options, obs_indices, fem_operators)

    return state_obs, state_full, Jac_obs.copy(), Jac_full.copy()

def forward_model(options, parameter, obs_indices):
    """
    使用 FEniCS 求解 2D 对流扩散方程，并解析计算精确的全状态雅可比矩阵。
    观测机制与训练端保持一致：使用 FEM 节点索引直接取值。
    """
    fe.set_log_level(fe.LogLevel.ERROR)

    # 1. 建立网格与有限元空间
    mesh = fe.UnitSquareMesh(14, 29) # 拓扑自由度绝对等于 450
    V = fe.FunctionSpace(mesh, 'CG', 1)
    coords = V.tabulate_dof_coordinates().reshape((-1, 2))
    n_nodes = coords.shape[0]

    def boundary_marker(x, on_boundary):
        return on_boundary

    bc = fe.DirichletBC(V, fe.Constant(0.0), boundary_marker)

    # 3. 设置初始浓度 c_0
    c_n = fe.Function(V)
    c_n.vector().set_local(parameter)
    c_n.vector().apply('insert')
    bc.apply(c_n.vector())

    # =========================================================================
    # 🧠 核心黑科技：初始化雅可比矩阵（敏感度场）
    # =========================================================================
    S_list = [fe.Function(V) for _ in range(n_nodes)]
    for j in range(n_nodes):
        S_list[j].vector()[j] = 1.0
        S_list[j].vector().apply('insert')
        bc.apply(S_list[j].vector())

    # 4. 物理与时间步进参数
    dt = getattr(options, 'time_dt', 0.1)
    kappa = getattr(options, 'kappa', 0.001)
    velocity_value = get_velocity(options)
    if not getattr(forward_model, '_printed_pde_parameters', False):
        print('PDE parameters: time_dt=%s, kappa=%s, velocity=%s'%(
                dt, kappa, velocity_value))
        forward_model._printed_pde_parameters = True
    num_time_steps = getattr(
            options, 'num_time_steps',
            int(round(getattr(options, 'time_obs', 0.2) / dt)) + 1)
    num_steps = num_time_steps - 1
    obs_indices = np.asarray(obs_indices, dtype=int).flatten()

    # 5. 定义状态步进的变分形式
    c = fe.TrialFunction(V)
    v = fe.TestFunction(V)
    velocity = fe.Constant(velocity_value)
    diffusivity = fe.Constant(kappa)

    # 状态方程的弱形式 (隐式欧拉)
    F_c = (c * v * fe.dx - c_n * v * fe.dx
           + dt * fe.dot(velocity, fe.grad(c)) * v * fe.dx
           + dt * diffusivity * fe.dot(fe.grad(c), fe.grad(v)) * fe.dx)
    a_c, L_c = fe.lhs(F_c), fe.rhs(F_c)

    # 敏感度传播方程
    S_trial = fe.TrialFunction(V)
    S_n = fe.Function(V)
    F_S = (S_trial * v * fe.dx - S_n * v * fe.dx
           + dt * fe.dot(velocity, fe.grad(S_trial)) * v * fe.dx
           + dt * diffusivity * fe.dot(fe.grad(S_trial), fe.grad(v)) * fe.dx)
    a_S, L_S = fe.lhs(F_S), fe.rhs(F_S)

    A_c = fe.assemble(a_c)
    bc.apply(A_c)
    A_S = fe.assemble(a_S)
    bc.apply(A_S)

    # 6. 时间步进求解
    c_next = fe.Function(V)
    S_next = fe.Function(V)
    state_obs_time_series = [c_n.vector().get_local()[obs_indices]]

    for step in range(num_steps):
        # (a) 推进求解当前步的浓度状态 c
        b_c = fe.assemble(L_c)
        bc.apply(b_c)
        fe.solve(A_c, c_next.vector(), b_c)
        c_n.assign(c_next)

        # (b) 推进求解 450 个敏感度场
        for j in range(n_nodes):
            S_n.assign(S_list[j])
            b_S = fe.assemble(L_S)
            bc.apply(b_S)
            fe.solve(A_S, S_next.vector(), b_S)
            S_list[j].assign(S_next)
        state_obs_time_series.append(c_n.vector().get_local()[obs_indices])

    # 7. 组装全状态雅可比矩阵 Jac_full
    state_full = c_n.vector().get_local().copy()
    Jac_full = np.zeros((n_nodes, n_nodes))
    for j in range(n_nodes):
        Jac_full[:, j] = S_list[j].vector().get_local()

    # 8. 提取观测状态并组装观测雅可比矩阵 Jac_obs
    state_obs = np.asarray(state_obs_time_series).reshape(-1)
    Jac_obs = Jac_full[obs_indices, :]

    return state_obs, state_full, Jac_obs, Jac_full
