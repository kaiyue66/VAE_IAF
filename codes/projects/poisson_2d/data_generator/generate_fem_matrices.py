"""生成 Poisson 2D 数据和训练端共用的 FEM prematrix。"""
import os
import sys
import numpy as np
import yaml
from scipy import sparse
from tqdm import tqdm

try:
    import dolfin as fe
except Exception as exc:
    raise RuntimeError(
            'Failed to import dolfin. Run this script in the FEniCS '
            'environment, for example: conda run -n fenics_legacy python '
            '/home/jlzhao/uq-vae/codes/projects/poisson_2d/data_generator/'
            'generate_fem_matrices.py') from exc

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from filepaths import FilePaths


class Options:
    """从当前选择的 options 文件读取矩阵生成配置。"""
    def __init__(self):
        config_dir = os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                'config_files')
        # 使用 options_vae.yaml 生成 VAE 矩阵；使用 options_vaeiaf.yaml 生成 IAF 矩阵。
        options_file = 'options_vae.yaml'
        # options_file = 'options_vaeiaf.yaml'
        self.options_file = os.path.join(config_dir, options_file)

        with open(self.options_file, 'r') as f:
            opt = yaml.safe_load(f)
        for key, val in opt.items():
            setattr(self, key, val)


def build_mesh_and_space(parameter_dimensions):
    """按 n=s^2 构造 UnitSquareMesh，保证自由度数等于配置维度。"""
    side = int(round(np.sqrt(int(parameter_dimensions))))
    if side * side != int(parameter_dimensions):
        raise ValueError('parameter_dimensions must be a square number.')
    mesh = fe.UnitSquareMesh(side - 1, side - 1)
    V = fe.FunctionSpace(mesh, 'CG', 1)
    return mesh, V


def boundary_dofs(V):
    """获取零 Dirichlet 边界自由度索引。"""
    def boundary_marker(x, on_boundary):
        return on_boundary

    bc = fe.DirichletBC(V, fe.Constant(0.0), boundary_marker)
    return np.array(sorted(bc.get_boundary_values().keys()), dtype=int)


def local_prestiffness(vertices_coords):
    """计算单个三角形上的线性元 prestiffness 局部矩阵。"""
    L = np.array([[-1.0, 1.0, 0.0], [-1.0, 0.0, 1.0]])
    jac_t = L @ vertices_coords
    det_jac = abs(np.linalg.det(jac_t))
    S = np.linalg.inv(jac_t) @ L
    return (S.T @ S) * det_jac / 6.0


def assemble_prestiffness(mesh, V, boundary_indices):
    """组装训练端使用的 sparse prematrix。"""
    n_nodes = V.dim()
    boundary_set = set(np.asarray(boundary_indices, dtype=int).tolist())
    rows = []
    cols = []
    data = []

    dof_coords = V.tabulate_dof_coordinates().reshape((n_nodes, 2))
    dofmap = V.dofmap()
    for cell in tqdm(fe.cells(mesh), desc='prestiffness', unit='cell'):
        cell_dofs = np.asarray(dofmap.cell_dofs(cell.index()), dtype=int)
        vertices_coords = dof_coords[cell_dofs, :]
        element_matrix = local_prestiffness(vertices_coords)

        for local_parameter, parameter_dof in enumerate(cell_dofs):
            if int(parameter_dof) in boundary_set:
                continue
            for local_i, row_dof in enumerate(cell_dofs):
                if int(row_dof) in boundary_set:
                    continue
                for local_j, col_dof in enumerate(cell_dofs):
                    if int(col_dof) in boundary_set:
                        continue
                    rows.append(int(row_dof) * n_nodes + int(col_dof))
                    cols.append(int(parameter_dof))
                    data.append(float(element_matrix[local_i, local_j]))

    return sparse.coo_matrix(
            (data, (rows, cols)),
            shape=(n_nodes * n_nodes, n_nodes)).tocsr()


def assemble_boundary_matrix(n_nodes, boundary_indices):
    """边界自由度使用对角矩阵约束为零。"""
    boundary_indices = np.asarray(boundary_indices, dtype=int)
    return sparse.csr_matrix(
            (np.ones(boundary_indices.size), (boundary_indices, boundary_indices)),
            shape=(n_nodes, n_nodes))


def assemble_load_vector(V, boundary_indices):
    """组装右端项 f=1，并将边界自由度置零。"""
    v = fe.TestFunction(V)
    load = fe.assemble(fe.Constant(1.0) * v * fe.dx).get_local()
    load[np.asarray(boundary_indices, dtype=int)] = 0.0
    return sparse.csr_matrix(load.reshape(1, -1))


def main():
    options = Options()
    filepaths = FilePaths(options)
    mesh, V = build_mesh_and_space(options.parameter_dimensions)
    n_nodes = V.dim()
    if n_nodes != int(options.parameter_dimensions):
        raise ValueError('FEM dof count does not match parameter_dimensions.')

    coords = V.tabulate_dof_coordinates().reshape((n_nodes, 2))
    boundary_indices = boundary_dofs(V)

    tqdm.write('options_file: %s' % options.options_file)
    tqdm.write('directory_dataset: %s' % filepaths.directory_dataset)
    tqdm.write('parameter_dimensions: %d' % n_nodes)

    prestiffness = assemble_prestiffness(mesh, V, boundary_indices)
    boundary_matrix = assemble_boundary_matrix(n_nodes, boundary_indices)
    load_vector = assemble_load_vector(V, boundary_indices)

    sparse.save_npz(filepaths.prestiffness + '.npz', prestiffness)
    sparse.save_npz(filepaths.boundary_matrix + '.npz', boundary_matrix)
    sparse.save_npz(filepaths.load_vector + '.npz', load_vector)

    coord_path = os.path.join(
            filepaths.directory_dataset, 'dof_coordinates_n%d.csv' % n_nodes)
    boundary_path = os.path.join(
            filepaths.directory_dataset, 'boundary_indices_n%d.csv' % n_nodes)
    np.savetxt(coord_path, coords, delimiter=',')
    np.savetxt(
            boundary_path, boundary_indices, delimiter=',',
            header='boundary_indices', comments='', fmt='%d')

    tqdm.write('saved prestiffness: %s.npz' % filepaths.prestiffness)
    tqdm.write('saved boundary_matrix: %s.npz' % filepaths.boundary_matrix)
    tqdm.write('saved load_vector: %s.npz' % filepaths.load_vector)
    tqdm.write('saved dof metadata: %s, %s' % (coord_path, boundary_path))


if __name__ == '__main__':
    main()
