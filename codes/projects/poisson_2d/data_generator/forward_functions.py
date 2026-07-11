"""Poisson 2D 数据生成用前向模型。"""
import os
import numpy as np
from scipy import sparse
from scipy.sparse import linalg as sparse_linalg


def get_softplus_epsilon(options):
    """读取 latent-to-coefficient 变换使用的正下界。"""
    if isinstance(options, dict):
        return float(options.get('epsilon', 1e-6))
    return float(getattr(options, 'epsilon', 1e-6))


def softplus_np(x):
    """稳定计算 softplus(x)。"""
    x = np.asarray(x, dtype=np.float64)
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)


def latent_to_diffusion(parameter, options):
    """将 latent Gaussian field m 转换为正扩散系数 a。"""
    return softplus_np(parameter) + get_softplus_epsilon(options)


def load_fem_operators_poisson_matrix(options, filepaths):
    """读取 Poisson prematrix、边界矩阵和载荷向量。"""
    prestiffness = sparse.load_npz(filepaths.prestiffness + '.npz').tocsr()
    boundary_matrix = sparse.load_npz(filepaths.boundary_matrix + '.npz').tocsr()
    load_vector = sparse.load_npz(filepaths.load_vector + '.npz').tocsr()

    boundary_matrix = float(options.boundary_matrix_constant) * boundary_matrix
    load_vector = -float(options.load_vector_constant) * np.asarray(
            load_vector.todense()).reshape(-1)

    return {
            'prestiffness': prestiffness,
            'boundary_matrix': boundary_matrix,
            'load_vector': load_vector,
    }


def load_dof_metadata(filepaths, parameter_dimensions):
    """读取矩阵生成阶段保存的自由度坐标和边界索引。"""
    coord_path = os.path.join(
            filepaths.directory_dataset,
            'dof_coordinates_n%d.csv' % parameter_dimensions)
    boundary_path = os.path.join(
            filepaths.directory_dataset,
            'boundary_indices_n%d.csv' % parameter_dimensions)

    if not os.path.exists(coord_path) or not os.path.exists(boundary_path):
        raise FileNotFoundError(
                'Missing dof metadata. Run generate_fem_matrices.py first: '
                '%s, %s' % (coord_path, boundary_path))

    coords = np.loadtxt(coord_path, delimiter=',')
    boundary_indices = np.loadtxt(
            boundary_path, delimiter=',', skiprows=1, dtype=int)
    boundary_indices = np.asarray(boundary_indices, dtype=int).reshape(-1)
    return coords, boundary_indices


def assemble_stiffness_from_prematrix(parameter, fem_operators, n_nodes,
                                      options=None):
    """使用 prematrix 按训练端约定组装当前样本的 stiffness matrix。"""
    parameter = np.asarray(parameter, dtype=np.float64).reshape(n_nodes)
    if options is not None:
        parameter = latent_to_diffusion(parameter, options)
    stiffness_flat = fem_operators['prestiffness'].dot(parameter)
    return sparse.csr_matrix(stiffness_flat.reshape((n_nodes, n_nodes)))


def forward_model_poisson_matrix(options, parameter, obs_indices, fem_operators):
    """使用预计算 FEM prematrix 求解 Poisson 方程。"""
    n_nodes = int(options.parameter_dimensions)
    obs_indices = np.asarray(obs_indices, dtype=int).reshape(-1)

    stiffness = assemble_stiffness_from_prematrix(
            parameter, fem_operators, n_nodes, options)
    system_matrix = (stiffness + fem_operators['boundary_matrix']).tocsc()
    state_full = sparse_linalg.spsolve(system_matrix, fem_operators['load_vector'])
    state_full = np.asarray(state_full, dtype=np.float64).reshape(n_nodes)
    state_obs = state_full[obs_indices]

    return state_obs, state_full


def forward_model_poisson(options, parameter, obs_indices):
    """使用 FEniCS 直接求解 Poisson 方程，用于小样本验证。"""
    try:
        import dolfin as fe
    except Exception as exc:
        raise RuntimeError(
                'FEniCS forward requires dolfin. Use the fenics_legacy '
                'environment for validation runs.') from exc

    side = int(round(np.sqrt(int(options.parameter_dimensions))))
    if side * side != int(options.parameter_dimensions):
        raise ValueError('parameter_dimensions must be a square number.')

    mesh = fe.UnitSquareMesh(side - 1, side - 1)
    V = fe.FunctionSpace(mesh, 'CG', 1)
    obs_indices = np.asarray(obs_indices, dtype=int).reshape(-1)

    coefficient = fe.Function(V)
    diffusion = latent_to_diffusion(parameter, options)
    coefficient.vector().set_local(
            np.asarray(diffusion, dtype=np.float64).reshape(-1))
    coefficient.vector().apply('insert')

    u = fe.TrialFunction(V)
    v = fe.TestFunction(V)
    solution = fe.Function(V)

    a = coefficient * fe.dot(fe.grad(u), fe.grad(v)) * fe.dx
    rhs = fe.Constant(1.0) * v * fe.dx

    def boundary_marker(x, on_boundary):
        return on_boundary

    bc = fe.DirichletBC(V, fe.Constant(0.0), boundary_marker)
    fe.solve(a == rhs, solution, bc)

    state_full = solution.vector().get_local().copy()
    state_obs = state_full[obs_indices]
    return state_obs, state_full
