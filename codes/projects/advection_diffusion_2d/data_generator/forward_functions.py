import numpy as np
import dolfin as fe

def forward_model(options, parameter, obs_points):
    """
    2D 对流扩散方程求解器。
    输入：
        options : 配置对象，需包含 time_dt, time_obs 等
        parameter : 长度为 parameter_dimensions 的数组，作为初始条件 c_0
        obs_points : 观测点坐标数组，形状 (num_obs_points, 2)
    返回：
        state_obs : 在观测时刻提取的观测点浓度值 (num_obs_points,)
        state_full : 在观测时刻所有节点上的浓度值 (parameter_dimensions,)
    """
    # 网格：14x29 保证节点数 450
    mesh = fe.UnitSquareMesh(14, 29)
    V = fe.FunctionSpace(mesh, 'CG', 1)

    # 边界条件：四周 Dirichlet c=0
    def boundary(x, on_boundary):
        return on_boundary

    bc = fe.DirichletBC(V, fe.Constant(0.0), boundary)

    # 初始条件：将 parameter 插值到有限元空间
    c_n = fe.Function(V)
    # 获取所有节点坐标
    coords = V.tabulate_dof_coordinates().reshape((-1, 2))
    # 确保长度匹配
    assert len(parameter) == coords.shape[0], \
        f"parameter length {len(parameter)} != nodes {coords.shape[0]}"
    # 将 parameter 赋值给节点
    c_n.vector().set_local(parameter)
    c_n.vector().apply('insert')

    # 时间参数
    dt = options.time_dt  # 0.1
    T = options.time_obs  # 0.2
    num_steps = int(round(T / dt))  # 2

    # 变分形式
    c = fe.TrialFunction(V)
    v = fe.TestFunction(V)

    # 对流速度 (1.0, 0.5)
    velocity = fe.Constant((1.0, 0.5))
    # 扩散系数 0.001
    diffusivity = fe.Constant(0.001)

    # 弱形式：F = c*v*dx - c_n*v*dx + dt*velocity·grad(c)*v*dx + dt*diffusivity*grad(c)·grad(v)*dx
    F = (c * v * fe.dx
         - c_n * v * fe.dx
         + dt * fe.dot(velocity, fe.grad(c)) * v * fe.dx
         + dt * diffusivity * fe.dot(fe.grad(c), fe.grad(v)) * fe.dx)

    a, L = fe.lhs(F), fe.rhs(F)

    # 时间步进
    c_next = fe.Function(V)
    for step in range(num_steps):
        fe.solve(a == L, c_next, bc)
        c_n.assign(c_next)

    # 提取全状态（所有节点上的浓度值）
    state_full = c_n.vector().get_local().copy()

    # 在 t = T 时刻提取观测点
    num_obs = obs_points.shape[0]
    state_obs = np.zeros(num_obs)
    for i, pt in enumerate(obs_points):
        # 使用 FEniCS 的 point evaluation
        try:
            state_obs[i] = c_n(pt)
        except Exception:
            # 如果点不在网格内（边界附近），使用最近节点值
            # 简单处理：找到最近节点
            dist = np.linalg.norm(coords - pt, axis=1)
            idx = np.argmin(dist)
            state_obs[i] = c_n.vector().get_local()[idx]

    return state_obs, state_full
