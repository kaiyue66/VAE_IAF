import numpy as np
import dolfin as fe

def advection_diffusion_2d(parameter, mesh, V, dt, num_time_steps, obs_indices):
    """
    Solve the 2D advection‑diffusion equation for a given initial condition.

    Parameters
    ----------
    parameter : ndarray of shape (num_nodes,)
        Initial concentration field (c0) at mesh nodes.
    mesh : fe.Mesh
        Unit square mesh.
    V : fe.FunctionSpace
        Lagrange function space (CG1).
    dt : float
        Time step size.
    num_time_steps : int
        Number of time steps to integrate.
    obs_indices : ndarray of ints
        Indices of observation points (node indices).

    Returns
    -------
    state_obs : ndarray of shape (len(obs_indices),)
        Concentration at observation points at final time.
    """
    # Create initial condition function
    c0 = fe.Function(V)
    c0.vector()[:] = parameter

    # Define trial and test functions
    c = fe.TrialFunction(V)
    v = fe.TestFunction(V)

    # Previous time step solution
    c_n = fe.Function(V)
    c_n.assign(c0)

    # Variational form (fully implicit)
    F = (c * v * fe.dx
         - c_n * v * fe.dx
         + dt * fe.dot(fe.Constant((1.0, 0.5)), fe.grad(c)) * v * fe.dx
         + dt * 0.001 * fe.dot(fe.grad(c), fe.grad(v)) * fe.dx)

    a, L = fe.lhs(F), fe.rhs(F)

    # Dirichlet boundary condition (c = 0 on all boundaries)
    def boundary(x, on_boundary):
        return on_boundary
    bc = fe.DirichletBC(V, fe.Constant(0.0), boundary)

    # Time stepping
    for n in range(num_time_steps):
        fe.solve(a == L, c_n, bc)

    # Extract values at observation nodes
    state_obs = c_n.vector()[obs_indices]

    return state_obs
